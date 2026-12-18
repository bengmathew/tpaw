use bytes::Bytes;
use serde::Serialize;

use super::store::{MarketDataStore, STORE};
use crate::utils::ny_tz::get_now_in_ny_tz;

use super::market_data_defs::{
    DailyMarketDataForPresets, VTAndBNDData, MARKET_DATA_FOR_PRESETS_DIRECTORY,
    MARKET_DATA_VT_AND_BND_DIRECTORY,
};

pub async fn upload_daily_market_data_series(
    for_presets_series: &[DailyMarketDataForPresets],
    vt_and_bnd_series: &[VTAndBNDData],
) {
    upload(
        &STORE,
        for_presets_series,
        MARKET_DATA_FOR_PRESETS_DIRECTORY,
    )
    .await;
    upload(&STORE, vt_and_bnd_series, MARKET_DATA_VT_AND_BND_DIRECTORY).await;
}

async fn upload<T: Serialize>(store: &MarketDataStore, series: &[T], directory: &str) {
    let previous = store.latest_file(directory).await;
    let base = get_now_in_ny_tz()
        .format("%Y-%m-%d-%H-%M-%S-%Z")
        .to_string();
    let archive = format!("{}/{}.json", directory, base);
    let latest = format!("{}/latest/{}.json", directory, base);
    let content = Bytes::from(serde_json::to_vec(series).unwrap());
    let content_type = "application/octet-stream";

    store
        .upload(&archive, content.clone(), content_type)
        .await
        .unwrap();
    store.upload(&latest, content, content_type).await.unwrap();
    if let Some(old) = previous.filter(|old| old != &latest) {
        store.delete(&old).await.unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::market_data::{
        download_daily_market_data_series::download,
        market_data_defs::VTAndBNDData_PercentageChangeFromLastClose,
    };
    use std::fs;
    use url::Url;

    #[tokio::test]
    async fn first_upload_creates_the_series_under_the_configured_root() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("market data");
        let url = Url::from_directory_path(&root).unwrap();
        let store = MarketDataStore::new(url.as_str(), None).unwrap();
        let dir = MARKET_DATA_VT_AND_BND_DIRECTORY;
        let data = [VTAndBNDData {
            closing_time_ms: 1234,
            percentage_change_from_last_close: VTAndBNDData_PercentageChangeFromLastClose {
                vt: 0.01,
                bnd: -0.02,
            },
        }];

        upload(&store, &data, dir).await;
        assert_eq!(download::<VTAndBNDData>(&store, dir).await, data);
        assert!(root.join(dir).join("latest").is_dir());
        assert!(store
            .latest_file(MARKET_DATA_FOR_PRESETS_DIRECTORY)
            .await
            .is_none());
    }

    #[tokio::test]
    async fn local_update_replaces_latest_and_preserves_archives() {
        let tmp = tempfile::tempdir().unwrap();
        let url = Url::from_directory_path(tmp.path()).unwrap();
        let store = MarketDataStore::new(url.as_str(), None).unwrap();
        let dir = MARKET_DATA_FOR_PRESETS_DIRECTORY;
        let root = tmp.path().join(dir);
        fs::create_dir_all(root.join("latest")).unwrap();
        fs::write(root.join("latest/old.json"), b"[]").unwrap();
        fs::write(root.join("old.json"), b"[]").unwrap();

        let data = [DailyMarketDataForPresets::new_for_testing(1234)];
        upload(&store, &data, dir).await;
        assert_eq!(
            download::<DailyMarketDataForPresets>(&store, dir).await,
            data
        );
        let latest = store.latest_file(dir).await.unwrap();
        let archive = latest.replace("/latest/", "/");
        assert_eq!(
            fs::read(tmp.path().join(archive)).unwrap(),
            serde_json::to_vec(&data).unwrap()
        );
        assert!(!root.join("latest/old.json").exists());
        assert_eq!(fs::read(root.join("old.json")).unwrap(), b"[]");
    }
}
