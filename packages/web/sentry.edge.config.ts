import * as Sentry from '@sentry/nextjs'
import { sentryOptions } from './src/Utils/SentryOptions'

Sentry.init(sentryOptions)
