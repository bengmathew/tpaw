import * as Sentry from '@sentry/nextjs'
import { sentryOptions, sentryTunnelPath } from './src/Utils/SentryOptions'

Sentry.init({
  ...sentryOptions,
  integrations: (integrations) => [
    ...integrations.filter((integration) => integration.name !== 'Dedupe'),
    Sentry.serveTunnelIntegration({ path: sentryTunnelPath }),
  ],
})
