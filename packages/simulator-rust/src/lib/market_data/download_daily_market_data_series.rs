use super::{
    market_data_defs::{
        DailyMarketDataForPresets, VTAndBNDData, MARKET_DATA_FOR_PRESETS_DIRECTORY,
        MARKET_DATA_VT_AND_BND_DIRECTORY,
    },
    store::{MarketDataStore, STORE},
};
use serde::de::DeserializeOwned;

pub async fn download_daily_market_data_series(
) -> (Vec<DailyMarketDataForPresets>, Vec<VTAndBNDData>) {
    futures::join!(
        download(&STORE, MARKET_DATA_FOR_PRESETS_DIRECTORY),
        download(&STORE, MARKET_DATA_VT_AND_BND_DIRECTORY)
    )
}

pub(super) async fn download<T: DeserializeOwned>(
    store: &MarketDataStore,
    directory: &str,
) -> Vec<T> {
    let filename = store.latest_file(directory).await.unwrap_or_else(|| {
        panic!(
            "Missing market data. Seed {}/latest in the configured store",
            directory
        )
    });
    let bytes = store.download(&filename).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}
