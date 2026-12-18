import { sentryOptions, sentryTunnelPath } from './SentryOptions'

test('uses the existing Sentry ingress path', () => {
  expect(sentryTunnelPath).toBe('/__ingress')
})

test('disables automatic collection of plan data', () => {
  expect(sentryOptions.dataCollection).toMatchObject({
    httpBodies: [],
    graphQL: { document: false, variables: false },
    databaseQueryData: false,
    stackFrameVariables: false,
    urlQueryParams: false,
  })
})

test('drops console breadcrumbs and keeps other breadcrumbs', () => {
  const log = { category: 'console', message: 'private plan data' }
  const navigation = { category: 'navigation' }
  expect(sentryOptions.beforeBreadcrumb(log)).toBeNull()
  expect(sentryOptions.beforeBreadcrumb(navigation)).toEqual(navigation)
})

test('redacts plan parameters in request URLs and query strings', () => {
  const event = sentryOptions.beforeSend({
    type: undefined,
    request: {
      url: 'https://planner.example/plan?params=private&section=risk',
      query_string: 'params=private&section=risk',
    },
  })

  expect(event.request).toEqual({
    url: 'https://planner.example/plan?params=redacted&section=risk',
    query_string: 'params=redacted&section=risk',
  })
})
