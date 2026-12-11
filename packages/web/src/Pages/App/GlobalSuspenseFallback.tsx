import { useEffect } from 'react'
import { createContext } from '../../Utils/CreateContext'

// Keep the same spinner mounted through plan loading and the first simulation.
export const [GlobalSuspenseFallbackContext, useGlobalSuspenseFallbackContext] =
  createContext<{
    setGlobalSuspend: (suspend: boolean) => void
  }>('GlobalSuspenseFallbackContext')

export const TriggerSuspenseFallback = ({
  setGlobalSuspend,
}: {
  setGlobalSuspend: (suspend: boolean) => void
}) => {
  useEffect(() => {
    setGlobalSuspend(true)
    return () => setGlobalSuspend(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  return <></>
}
