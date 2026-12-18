use lazy_static::lazy_static;
use std::env;

pub struct Config {
    pub port: u64,
    pub market_data_url: String,
    pub fred_api_key: String,
    pub eod_api_key: String,
    pub sentry_dsn: String,
    pub gcp_key_path: Option<String>,
    pub server_to_server_token: String,
    pub cors_allow_origin_ending_list: Vec<String>,
}

lazy_static! {
    pub static ref CONFIG: Config = Config {
        port: env::var("PORT").unwrap().parse().unwrap(),
        market_data_url: env::var("MARKET_DATA_URL").unwrap_or_else(|_| {
            let bucket =
                env::var("MARKET_DATA_BUCKET").expect("Set MARKET_DATA_URL or MARKET_DATA_BUCKET");
            format!("gs://{}", bucket)
        }),
        fred_api_key: env::var("FRED_API_KEY").unwrap(),
        eod_api_key: env::var("EOD_API_KEY").unwrap(),
        sentry_dsn: env::var("SENTRY_DSN").unwrap(),
        gcp_key_path: env::var("GCP_KEY_PATH")
            .or_else(|_| env::var("GCP_KEY_PATH_OR_LOCAL_MARKET_DATA_BUCKET"))
            .ok()
            .filter(|path| path != "local_market_data_bucket"),
        server_to_server_token: env::var("SERVER_TO_SERVER_TOKEN").unwrap(),
        cors_allow_origin_ending_list: env::var("CORS_ALLOW_ORIGIN_ENDING_LIST")
            .unwrap()
            .split(',')
            .map(|s| s.to_string())
            .collect(),
    };
}
