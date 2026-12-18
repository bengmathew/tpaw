use crate::config::CONFIG;
use bytes::Bytes;
use futures::TryStreamExt;
use object_store::{
    path::Path, prefix::PrefixStore, Attribute, ObjectStore, ObjectStoreExt, PutOptions,
};
use std::sync::LazyLock;
use url::Url;

pub(super) static STORE: LazyLock<MarketDataStore> = LazyLock::new(|| {
    MarketDataStore::new(&CONFIG.market_data_url, CONFIG.gcp_key_path.as_deref())
        .expect("Could not initialize market data storage")
});

pub(super) struct MarketDataStore {
    store: PrefixStore<Box<dyn ObjectStore>>,
    supports_content_type: bool,
}

impl MarketDataStore {
    pub(super) fn new(
        market_data_url: &str,
        gcp_key_path: Option<&str>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let url = Url::parse(market_data_url)?;
        if url.query().is_some() || url.fragment().is_some() {
            return Err("MARKET_DATA_URL must not contain a query or fragment".into());
        }
        let (store, prefix) = match url.scheme() {
            "file" => {
                // URL parsing alone would interpret file:relative as file:///relative.
                if !market_data_url.starts_with("file:///") {
                    return Err("Use an absolute file:/// path for MARKET_DATA_URL".into());
                }
                let store = object_store::parse_url(&url)?;
                let dir = url
                    .to_file_path()
                    .map_err(|_| "Invalid local MARKET_DATA_URL")?;
                let mut builder = std::fs::DirBuilder::new();
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt;
                    builder.mode(0o700);
                }
                builder.recursive(true).create(&dir).map_err(|e| {
                    format!(
                        "Could not create market data directory {}: {}",
                        dir.display(),
                        e
                    )
                })?;
                store
            }
            "gs" => {
                let gcp_key_path =
                    gcp_key_path.ok_or("Set GCP_KEY_PATH for Google Cloud Storage")?;
                object_store::parse_url_opts(
                    &url,
                    [("google_application_credentials", gcp_key_path)],
                )?
            }
            _ => return Err("MARKET_DATA_URL must use file:/// or gs://".into()),
        };
        Ok(Self {
            // Keep all reads, listings and writes relative to the configured directory.
            store: PrefixStore::new(store, prefix),
            supports_content_type: url.scheme() == "gs",
        })
    }

    async fn list(&self, directory: &str) -> object_store::Result<Vec<String>> {
        self.store
            .list(Some(&Path::parse(directory)?))
            .map_ok(|object| object.location.to_string())
            .try_collect()
            .await
    }

    pub(super) async fn download(&self, name: &str) -> object_store::Result<Bytes> {
        self.store.get(&Path::parse(name)?).await?.bytes().await
    }

    pub(super) async fn upload(
        &self,
        name: &str,
        content: Bytes,
        content_type: &'static str,
    ) -> object_store::Result<()> {
        let mut options = PutOptions::default();
        // LocalFileSystem rejects uploads with object attributes.
        if self.supports_content_type {
            options
                .attributes
                .insert(Attribute::ContentType, content_type.into());
        }
        self.store
            .put_opts(&Path::parse(name)?, content.into(), options)
            .await?;
        Ok(())
    }

    pub(super) async fn delete(&self, name: &str) -> object_store::Result<()> {
        self.store.delete(&Path::parse(name)?).await
    }

    pub(super) async fn latest_file(&self, directory: &str) -> Option<String> {
        let mut files = self.list(&format!("{}/latest", directory)).await.unwrap();
        assert!(files.len() <= 1, "Multiple files in {}/latest", directory);
        files.pop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn local_storage_creates_missing_directories_and_keeps_existing_data() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("nested/market data");
        let url = Url::from_directory_path(&root).unwrap();
        MarketDataStore::new(url.as_str(), None).unwrap();
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);

        let file = root.join("keep.json");
        fs::write(&file, b"[]").unwrap();
        MarketDataStore::new(url.as_str(), None).unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"[]");
        let blocked = Url::from_file_path(&file).unwrap();
        assert!(MarketDataStore::new(blocked.as_str(), None).is_err());
    }

    #[test]
    fn gcs_uses_the_configured_credentials_file() {
        let url = "gs://market-data-test";
        let key = tempfile::NamedTempFile::new().unwrap();
        let path = key.path().to_str().unwrap();
        assert!(MarketDataStore::new(url, None).is_err());
        assert!(MarketDataStore::new(url, Some(path)).is_err());
        fs::write(key.path(), r#"{"type":"authorized_user","client_id":"test","client_secret":"test","refresh_token":"test"}"#).unwrap();
        MarketDataStore::new(url, Some(path)).unwrap();
    }

    #[test]
    fn unsupported_storage_urls_are_rejected() {
        for url in [
            "",
            "/tmp/data",
            "memory://",
            "gs:///missing-bucket",
            "file:relative",
            "file:///data?query",
        ] {
            assert!(MarketDataStore::new(url, None).is_err(), "{}", url);
        }
    }
}
