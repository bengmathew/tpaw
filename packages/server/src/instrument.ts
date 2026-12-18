import * as Sentry from '@sentry/node'
import { Config } from './Config.js'

Sentry.init({
  dsn: Config.sentry.dsn,
  integrations: [
    Sentry.httpIntegration(),
    Sentry.expressIntegration({ shouldHandleError: () => true }),
  ],
  tracesSampleRate: 0.01,
  dataCollection: {
    httpBodies: [],
    graphQL: { document: false, variables: false },
    databaseQueryData: false,
    stackFrameVariables: false,
    urlQueryParams: false,
  },
})
