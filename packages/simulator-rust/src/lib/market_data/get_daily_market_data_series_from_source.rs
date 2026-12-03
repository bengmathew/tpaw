use chrono::Datelike;
use futures::future::join_all;
use itertools::Itertools;

use crate::config::CONFIG;
use crate::market_data::market_data_defs::DailyMarketDataForPresets_Inflation;
use crate::ny_tz::get_market_closing_time_in_ny_tz_from_naive_date;
use crate::{constants::MIN_PLAN_PARAM_TIME_MS, utils::round::RoundP};
use chrono::DateTime;
use chrono::Duration;
use chrono::NaiveDate;
use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::market_data::market_data_defs::DailyMarketDataForPresets;
use crate::market_data::market_data_defs::DailyMarketDataForPresets_BondRates;
use crate::market_data::market_data_defs::DailyMarketDataForPresets_SP500;
use crate::market_data::market_data_defs::VTAndBNDData;

use crate::utils::ny_tz::get_now_in_ny_tz;

use super::market_data_defs::VTAndBNDData_PercentageChangeFromLastClose;

const LOOKBACK_IN_DAYS: i32 = 30;
fn get_data_start_time_in_utc() -> DateTime<Utc> {
    DateTime::<Utc>::from_timestamp_millis(MIN_PLAN_PARAM_TIME_MS).unwrap()
        - Duration::days(LOOKBACK_IN_DAYS.into())
}

pub async fn get_daily_market_data_series_from_source(
) -> (Vec<DailyMarketDataForPresets>, Vec<VTAndBNDData>) {
    let (inflation, sp500, bond_rates, vt_and_bnd) = futures::join!(
        get_inflation(),
        get_sp500(),
        get_bond_rates(),
        get_vt_and_bnd()
    );
    (combine_streams(inflation, sp500, bond_rates), vt_and_bnd)
}

async fn get_vt_and_bnd() -> Vec<VTAndBNDData> {
    let (bnd, vt) = futures::join!(get_from_eod("BND.US"), get_from_eod("VT.US"));

    bnd.iter()
        // Zip will stop at the shortest length, which is what we want.
        .zip(vt)
        .map(|(bnd, vt)| VTAndBNDData {
            closing_time_ms: {
                assert!(bnd.closing_time_ms == vt.closing_time_ms);
                bnd.closing_time_ms
            },
            percentage_change_from_last_close: VTAndBNDData_PercentageChangeFromLastClose {
                // Returns are calculated from adjusted close, not close, because
                // the adjusted close includes dividends and stock splits.
                vt: vt.percentage_change_from_last_adjusted_close,
                bnd: bnd.percentage_change_from_last_adjusted_close,
            },
        })
        .collect()
}

async fn get_bond_rates() -> Vec<DailyMarketDataForPresets_BondRates> {
    let start_year = get_data_start_time_in_utc().year();
    let current_year = get_now_in_ny_tz().year();
    // Treasury publishes a single archive for 2020–2023 and individual CSVs from 2024 onward.
    let historical_period = (start_year <= 2023).then(|| "2020-2023".to_owned());
    let yearly_periods = (start_year.max(2024)..=current_year).map(|year| year.to_string());
    // Treasury can return 404 when the User-Agent header is missing.
    let client = reqwest::Client::builder()
        .user_agent(concat!("TPAW-Simulator/", env!("CARGO_PKG_VERSION")))
        .build()
        .expect("build Treasury rates HTTP client");
    let requests = historical_period.into_iter().chain(yearly_periods).map(|period| {
        let client = &client;
        async move {
            let url = format!(
                "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives/par-real-yield-curve-rates-{period}.csv"
            );
            let text = client
                .get(url)
                .header("Cache-Control", "no-cache")
                .send()
                .await
                .and_then(reqwest::Response::error_for_status)
                .unwrap_or_else(|err| {
                    panic!("Failed to download Treasury rates for {}: {}", period, err)
                })
                .text()
                .await
                .unwrap_or_else(|err| {
                    panic!("Failed to read Treasury rates for {}: {}", period, err)
                });
            parse_bond_rates(&text, start_year)
        }
    });

    join_all(requests)
        .await
        .into_iter()
        .flatten()
        .sorted_by(|a, b| a.closing_time_ms.cmp(&b.closing_time_ms))
        .collect()
}

fn parse_bond_rates(text: &str, start_year: i32) -> Vec<DailyMarketDataForPresets_BondRates> {
    let mut csv = csv::Reader::from_reader(text.as_bytes());
    let headers = csv.headers().expect("read Treasury real yield CSV headers");
    let expected = ["Date", "5 YR", "7 YR", "10 YR", "20 YR", "30 YR"];
    assert!(
        headers.len() == expected.len()
            && headers
                .iter()
                .zip(expected)
                .all(|(actual, expected)| actual.eq_ignore_ascii_case(expected)),
        "Unexpected Treasury real yield CSV headers: {:?}",
        headers
    );

    csv.records()
        .filter_map(|row| {
            let row = row.expect("read Treasury real yield CSV row");
            let date = NaiveDate::parse_from_str(&row[0], "%m/%d/%Y")
                .unwrap_or_else(|err| panic!("Invalid Treasury rate date {:?}: {err}", &row[0]));
            if date.year() < start_year {
                return None;
            }

            let rate = |column| {
                parse_percent_string(&row[column]).unwrap_or_else(|| {
                    panic!("Invalid Treasury rate {:?} on {date}", &row[column]);
                })
            };
            Some(DailyMarketDataForPresets_BondRates {
                closing_time_ms: get_market_closing_time_in_ny_tz_from_naive_date(&date)
                    .timestamp_millis(),
                five_year: rate(1),
                seven_year: rate(2),
                ten_year: rate(3),
                twenty_year: rate(4),
                thirty_year: rate(5),
            })
        })
        .collect()
}

async fn get_sp500() -> Vec<DailyMarketDataForPresets_SP500> {
    get_from_eod("GSPC.INDX")
        .await
        .iter()
        .map(|x| DailyMarketDataForPresets_SP500 {
            closing_time_ms: x.closing_time_ms,
            // This data is used for CAPE calcualtions, which is the price to earnings ratio.
            // The price of the SP500 is given by close and not adjusted_close.
            value: x.close,
        })
        .collect()
}

async fn get_inflation() -> Vec<DailyMarketDataForPresets_Inflation> {
    let body = reqwest::Client::new()
        .get("https://api.stlouisfed.org/fred/series/observations")
        .query(&[
            ("api_key", CONFIG.fred_api_key.as_str()),
            ("series_id", "T10YIE"),
            ("file_type", "json"),
            (
                "observation_start",
                &get_data_start_time_in_utc().format("%Y-%m-%d").to_string(),
            ),
        ])
        .header("Cache-Control", "no-cache")
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();

    #[derive(Serialize, Deserialize, Debug)]
    struct Data {
        date: String,
        value: String,
    }

    #[derive(Serialize, Deserialize, Debug)]
    struct Response {
        observations: Vec<Data>,
    }
    serde_json::from_str::<Response>(&body)
        .unwrap()
        .observations
        .iter()
        .map(|x| {
            // Don't unwrap() because value for memorial day 2023-05-29 came
            // back as "." which fails parsing.
            let value = parse_percent_string(&x.value)?;
            Some(DailyMarketDataForPresets_Inflation {
                closing_time_ms: date_to_market_closing_time_ms(&x.date, "%Y-%m-%d"),
                value,
            })
        })
        .filter_map(|x| x)
        .collect::<Vec<DailyMarketDataForPresets_Inflation>>()
}

#[derive(Debug)]
struct EODData {
    closing_time_ms: i64,
    percentage_change_from_last_adjusted_close: f64,
    close: f64,
}

async fn get_from_eod(name: &str) -> Vec<EODData> {
    let current_time_ms = chrono::Utc::now().timestamp_millis();
    let body = reqwest::Client::new()
        .get(format!("https://eodhistoricaldata.com/api/eod/{}", name))
        .query(&[
            ("api_token", CONFIG.eod_api_key.as_str()),
            ("fmt", "json"),
            ("period", "d"), // daily
            ("order", "a"),  // ascending
            (
                "from",
                &get_data_start_time_in_utc().format("%Y-%m-%d").to_string(),
            ),
        ])
        .header("Cache-Control", "no-cache")
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();

    #[derive(Serialize, Deserialize, Debug)]
    struct Data {
        date: String,
        close: f64,
        adjusted_close: f64,
    }

    serde_json::from_str::<Vec<Data>>(&body)
        .unwrap()
        .windows(2)
        .map(|x| {
            let (prev, curr) = (&x[0], &x[1]);
            EODData {
                closing_time_ms: date_to_market_closing_time_ms(&curr.date, "%Y-%m-%d"),
                percentage_change_from_last_adjusted_close: (curr.adjusted_close
                    - prev.adjusted_close)
                    / prev.adjusted_close,
                close: curr.close,
            }
        })
        // For SP500 it can return intra-day data with, which looks like a closing
        // time in the future. Filter these out.
        .filter(|x| x.closing_time_ms < current_time_ms)
        .collect()
}

// We want to convert a string like "1.45" to 0.0145. Naively this would be
// converting to float and then dividing by 100, but that introduces floating
// point error in the division. This function handles the conversion without
// introducing floating point error.
fn parse_percent_string(s: &str) -> Option<f64> {
    let value = s.parse::<f64>().ok()?;
    let parts: Vec<&str> = s.split('.').collect();
    assert!(parts.len() == 1 || parts.len() == 2);
    let precision: i32 = if parts.len() == 1 {
        0
    } else {
        parts[1].len() as i32
    };
    Some((value / 100.0).round_p(precision + 2))
}

fn date_to_market_closing_time_ms(date: &str, format: &str) -> i64 {
    get_market_closing_time_in_ny_tz_from_naive_date(
        &NaiveDate::parse_from_str(date, format).unwrap(),
    )
    .timestamp_millis()
}

fn combine_streams(
    inflation: Vec<DailyMarketDataForPresets_Inflation>,
    sp500: Vec<DailyMarketDataForPresets_SP500>,
    bond_rates: Vec<DailyMarketDataForPresets_BondRates>,
) -> Vec<DailyMarketDataForPresets> {
    let inflation_closing_times_ms = inflation.iter().map(|x| x.closing_time_ms).collect_vec();
    let sp500_closing_times_ms = sp500.iter().map(|x| x.closing_time_ms).collect_vec();
    let bond_rates_closing_times_ms = bond_rates.iter().map(|x| x.closing_time_ms).collect_vec();

    let mut inflation_ptr = 0;
    let mut sp500_ptr = 0;
    let mut bond_rates_ptr = 0;

    let combined_start_closing_time_ms = vec![
        inflation_closing_times_ms[0],
        sp500_closing_times_ms[0],
        bond_rates_closing_times_ms[0],
    ]
    .into_iter()
    .max()
    .unwrap();

    let combined_closing_times_ms = inflation_closing_times_ms
        .iter()
        .chain(sp500_closing_times_ms.iter())
        .chain(bond_rates_closing_times_ms.iter())
        .map(|x| *x)
        .unique()
        .filter(|x| *x >= combined_start_closing_time_ms)
        .sorted()
        .collect_vec();

    combined_closing_times_ms
        .iter()
        .map(|timestamp| {
            fn advance_ptr(closing_times_ms: &Vec<i64>, curr: usize, timestamp: i64) -> usize {
                if curr == closing_times_ms.len() - 1 || closing_times_ms[curr + 1] > timestamp {
                    curr
                } else {
                    advance_ptr(closing_times_ms, curr + 1, timestamp)
                }
            }
            inflation_ptr = advance_ptr(&inflation_closing_times_ms, inflation_ptr, *timestamp);
            sp500_ptr = advance_ptr(&sp500_closing_times_ms, sp500_ptr, *timestamp);
            bond_rates_ptr = advance_ptr(&bond_rates_closing_times_ms, bond_rates_ptr, *timestamp);
            DailyMarketDataForPresets {
                closing_time_ms: *timestamp,
                inflation: inflation[inflation_ptr],
                sp500: sp500[sp500_ptr],
                bond_rates: bond_rates[bond_rates_ptr],
            }
        })
        .collect_vec()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case("date,5 yr,7 yr,10 yr,20 yr,30 yr")]
    #[case("Date,\"5 YR\",\"7 YR\",\"10 YR\",\"20 YR\",\"30 YR\"")]
    fn test_parse_bond_rates(#[case] header: &str) {
        let csv = format!(
            "{header}\n12/30/2022,1.66,1.62,1.58,1.60,1.63\n01/03/2023,1.61,1.59,1.57,1.60,1.62\n"
        );
        assert_eq!(
            parse_bond_rates(&csv, 2023),
            [DailyMarketDataForPresets_BondRates {
                closing_time_ms: date_to_market_closing_time_ms("01/03/2023", "%m/%d/%Y"),
                five_year: 0.0161,
                seven_year: 0.0159,
                ten_year: 0.0157,
                twenty_year: 0.0160,
                thirty_year: 0.0162,
            }]
        );
    }

    #[rstest]
    fn test_parse_percent_string() {
        assert_eq!(parse_percent_string("1.45"), Some(0.0145));
        assert_eq!(parse_percent_string("1.4567"), Some(0.014567));
        assert_eq!(parse_percent_string("0.14567"), Some(0.0014567));
        assert_eq!(parse_percent_string("0.014567"), Some(0.00014567));
    }
}
