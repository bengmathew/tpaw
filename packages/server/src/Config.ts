import { block, getAppPaths } from '@tpaw/common'
import { loadEnvFile } from 'node:process'
import { fGet } from './Utils/Utils.js'

// Production supplies environment variables without a .env file.
try {
  loadEnvFile()
} catch (error) {
  if (
    !(error instanceof Error) ||
    !('code' in error) ||
    error.code !== 'ENOENT'
  ) {
    throw error
  }
}

export const Config = {
  port: fGet(process.env['PORT']),
  status: {
    downForMaintenance: fGet(process.env['DOWN_FOR_MAINTENANCE']) === 'true',
    downForUpdate: fGet(process.env['DOWN_FOR_UPDATE']) === 'true',
  },
  interServerToken: fGet(process.env['INTER_SERVER_TOKEN']),
  isProduction: process.env['NODE_ENV'] === 'production',
  printServer:{
    url: fGet(process.env['PRINTSERVER_URL'])
  },
  frontend: {
    paths: getAppPaths(new URL(fGet(process.env['WEBSITE_URL']))),
  },
  google: {
    sql: {
      // Used by prisma client.
      databaseURL: fGet(process.env['DATABASE_URL']),
    },
    // Only needed in non Google hosted environments. This should be path to
    // JSON key file.
    applicationDefaultCredentials:
      process.env['GOOGLE_APPLICATION_CREDENTIALS'],
    transientDataBucket: fGet(process.env['TRANSIENT_DATA_BUCKET']),
  },
  postmark: {
    apiToken: fGet(process.env['POSTMARK_API_TOKEN']),
  },
  sentry: {
    dsn: fGet(process.env['SENTRY_DSN']),
  },
  eod: {
    apiKey: fGet(process.env['EOD_API_KEY']),
  },
  stLouisFed: {
    apiKey: fGet(process.env['ST_LOUIS_FED_API_KEY']),
  },
  debug: {
    authHeader: process.env['DEBUG_AUTH_HEADER'],
  },
}
