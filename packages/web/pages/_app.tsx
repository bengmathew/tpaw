import '../src/Utils/StringReplaceAllPolyfill'

import type { AppProps } from 'next/app'
import { useRouter } from 'next/dist/client/router'
import React, { Suspense, useEffect, useState } from 'react'
import { Slide, ToastContainer } from 'react-toastify'
import { GlobalErrorBoundary } from '../src/Pages/App/GlobalErrorBoundary'
import {
  GlobalSuspenseFallbackContext,
  TriggerSuspenseFallback,
} from '../src/Pages/App/GlobalSuspenseFallback'
import { WithFirebaseUser } from '../src/Pages/App/WithFirebaseUser'
import { WithRelayEnvironment } from '../src/Pages/App/WithRelayEnvironment'
import { WithSystemInfo } from '../src/Pages/App/WithSystemInfo'
import '../styles/globals.css'
import { WithMergeToServer } from '../src/Pages/App/WithMergeToServer'

import { Spinner } from '../src/Utils/View/Spinner'
import { clsx } from 'clsx'

const MyApp = React.memo(({ Component, pageProps }: AppProps) => {
  const router = useRouter()
  // Hard stop on static site generation. We are happy with static data fetching
  // and client side rendering. This relieves us of having to render a static
  // site in the absence of query parameters and local stores. You need both
  // render and router.isReady to handle case where there are query params, and
  // when there are no query params.
  const [render, setRender] = useState(false)
  useEffect(() => setRender(true), [])

  const [globalSuspend, setGlobalSuspend] = useState(false)
  if (!(render && router.isReady)) return <div></div>

  return (
    <GlobalErrorBoundary>
      <WithFirebaseUser>
        <WithRelayEnvironment>
          <WithSystemInfo>
            <WithMergeToServer>
              <GlobalSuspenseFallbackContext.Provider
                value={{ setGlobalSuspend }}
              >
                <Suspense
                  fallback={
                    <TriggerSuspenseFallback
                      setGlobalSuspend={setGlobalSuspend}
                    />
                  }
                >
                  <Component {...pageProps} />
                </Suspense>
              </GlobalSuspenseFallbackContext.Provider>
              {/* After the component, so it will be on top. */}
              <_TopLevelSuspenseFallback show={globalSuspend} />
            </WithMergeToServer>
          </WithSystemInfo>
        </WithRelayEnvironment>
        <ToastContainer position="bottom-center" transition={Slide} />
      </WithFirebaseUser>
    </GlobalErrorBoundary>
  )
})
export default MyApp

const _TopLevelSuspenseFallback = ({ show }: { show: boolean }) => {
  return (
    <div
      className={clsx(
        'page absolute top-0 left-0 w-full h-screen flex flex-col justify-center items-center bg-white',
        show ? 'block' : 'hidden',
      )}
    >
      <Spinner size="text-4xl" />
    </div>
  )
}
