import { sentryOptions, sentryTunnelPath } from './SentryOptions'

test('uses the existing Sentry ingress path', () => {
  expect(sentryTunnelPath).toBe('/__ingress')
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
