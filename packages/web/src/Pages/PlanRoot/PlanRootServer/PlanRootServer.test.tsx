import React, { act, StrictMode, Suspense } from 'react'
import { createRoot } from 'react-dom/client'
import { RelayEnvironmentProvider } from 'react-relay'
import { Environment, Network, RecordSource, Store } from 'relay-runtime'
import { PlanRootServer } from './PlanRootServer'

jest.mock('../../App/WithFirebaseUser', () => ({
  useUserGQLArgs: () => ({ userId: 'user', includeUser: true }),
}))
jest.mock('../../App/GlobalSuspenseFallback', () => ({
  useGlobalSuspenseFallbackContext: () => ({ setGlobalSuspend: jest.fn() }),
  TriggerSuspenseFallback: () => null,
}))
jest.mock('../../App/WithUser', () => ({
  WithUser: ({ children }: React.PropsWithChildren) => children,
}))
jest.mock('../PlanRootHelpers/UseWorkingPlan', () => ({
  TARGET_UNDO_DEPTH: 10,
}))
jest.mock('../../../AppPaths', () => ({ appPaths: {} }))
jest.mock('../PlanServerImpl/PlanServerImpl', () => ({
  PlanServerImpl: ({ reload }: { reload: () => void }) => (
    <button onClick={reload}>Reload</button>
  ),
}))

test('Strict Mode retries reuse the plan request until an explicit reload', async () => {
  const plan = {
    id: 'plan',
    slug: 'main',
    isMain: true,
    isDated: false,
    label: null,
    addedToServerAt: 1,
    sortTime: 1,
    lastSyncAt: 1,
    reverseHeadIndex: 0,
    planParamsPostBase: [],
  }
  const response = {
    data: {
      user: {
        id: 'user',
        plans: [plan],
        nonPlanParams: '{}',
        nonPlanParamsLastUpdatedAt: 1,
        plan,
      },
    },
  }
  let respond: () => void
  const request = jest.fn(
    () =>
      new Promise<typeof response>((resolve) => {
        respond = () => resolve(response)
      }),
  )
  const environment = new Environment({
    network: Network.create(request),
    store: new Store(new RecordSource()),
  })
  const container = document.createElement('div')
  const root = createRoot(container)
  const globals = globalThis as typeof globalThis & {
    IS_REACT_ACT_ENVIRONMENT?: boolean
  }
  const previous = globals.IS_REACT_ACT_ENVIRONMENT
  globals.IS_REACT_ACT_ENVIRONMENT = true
  try {
    await act(async () =>
      root.render(
        <StrictMode>
          <RelayEnvironmentProvider environment={environment}>
            <Suspense fallback={null}>
              <PlanRootServer
                src={{ type: 'serverMain' }}
                pdfReportInfo={{ isShowing: false, show: jest.fn() }}
              />
            </Suspense>
          </RelayEnvironmentProvider>
        </StrictMode>,
      ),
    )
    await act(async () => respond())
    expect(request).toHaveBeenCalledTimes(1)
    await act(async () => container.querySelector('button')!.click())
    await act(async () => respond())
    expect(request).toHaveBeenCalledTimes(2)
    expect(container.textContent).toBe('Reload')
  } finally {
    act(() => root.unmount())
    globals.IS_REACT_ACT_ENVIRONMENT = previous
  }
})
