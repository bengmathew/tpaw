import { expressIntegration, init } from '@sentry/node'
import chalk from 'chalk'
import 'source-map-support/register.js'
import { cli } from './CLI/CLI.js'
import './CLI/CLIScratch.js'
import { Config } from './Config.js'

async function main() {
  try {
    init({
      dsn: Config.sentry.dsn,
      integrations: [expressIntegration({ shouldHandleError: () => true })],
      tracesSampleRate: 0.01,
      traceLifecycle: 'static',
      dataCollection: {
        userInfo: false,
        cookies: false,
        httpHeaders: false,
        httpBodies: [],
        stackFrameVariables: false,
        urlQueryParams: false,
      },
      beforeBreadcrumb: (breadcrumb) =>
        breadcrumb.category === 'console' ? null : breadcrumb,
    })

    // Initialize Sentry before loading Express.
    await import('./HTTP/serve.js')
    await cli.parseAsync()
    console.log(chalk.green('DONE'))
  } catch (e) {
    console.error(e)
    process.exit(1)
  }
}
await main()
