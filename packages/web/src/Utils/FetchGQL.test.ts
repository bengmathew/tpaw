/** @jest-environment node */

import { toast } from 'react-toastify'
import { fetchGQL } from './FetchGQL'

jest.mock('../Pages/Config', () => ({
  Config: {
    client: {
      debug: {},
      urls: { backend: 'https://backend.example' },
    },
  },
}))

jest.mock('react-toastify', () => ({ toast: jest.fn() }))

const fetchPing = () => fetchGQL(null)({ text: '{ ping }' }, {})

afterEach(() => {
  jest.restoreAllMocks()
  jest.clearAllMocks()
})

test('reports a failed fetch as a network error', async () => {
  jest
    .spyOn(globalThis, 'fetch')
    .mockRejectedValue(new TypeError('fetch failed'))

  await expect(fetchPing()).rejects.toMatchObject({ code: 'networkError' })
})

test.each([
  [503, 'downForMaintenance', 'serverDownForMaintenance'],
  [503, 'downForUpdate', 'serverDownForUpdate'],
  [400, 'clientNeedsUpdate', 'clientNeedsUpdate'],
  [500, 'unknownError', 'serverError'],
])(
  'reports HTTP %i with app error header %s as %s',
  async (status, header, code) => {
    jest.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(header, {
        status,
        headers: { 'x-app-error-code': header },
      }),
    )

    await expect(fetchPing()).rejects.toMatchObject({ code })
  },
)

test.each([
  [400, 'Invalid variable value'],
  [200, 'Resolver failed'],
])(
  'reports GraphQL errors in HTTP %i as server errors',
  async (status, message) => {
    jest
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(Response.json({ errors: [{ message }] }, { status }))

    await expect(fetchPing()).rejects.toMatchObject({ code: 'serverError' })
  },
)

test('returns GraphQL data and shows the new-client-version notice', async () => {
  const data = { data: { ping: 'pong' } }
  const fetch = jest.spyOn(globalThis, 'fetch').mockResolvedValue(
    Response.json(data, {
      headers: { 'x-app-new-client-version': 'true' },
    }),
  )

  await expect(fetchPing()).resolves.toEqual(data)
  expect(fetch).toHaveBeenCalledWith(
    'https://backend.example/gql',
    expect.anything(),
  )
  expect(toast).toHaveBeenCalledWith(
    expect.any(String),
    expect.objectContaining({ toastId: 'newClientVersion' }),
  )
})
