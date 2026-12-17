import { assert } from '@tpaw/common'
import React, { Suspense, useCallback, useEffect } from 'react'
import {
  graphql,
  PreloadedQuery,
  usePreloadedQuery,
  useQueryLoader,
} from 'react-relay'
import { AppError } from '../../App/AppError'
import { useUserGQLArgs } from '../../App/WithFirebaseUser'
import { TARGET_UNDO_DEPTH } from '../PlanRootHelpers/UseWorkingPlan'
import { SimulationParams } from '../PlanRootHelpers/WithSimulation'
import { PlanRootServerQuery } from './__generated__/PlanRootServerQuery.graphql'
import { WithUser } from '../../App/WithUser'
import { PlanServerImpl } from '../PlanServerImpl/PlanServerImpl'
import { appPaths } from '../../../AppPaths'
import {
  TriggerSuspenseFallback,
  useGlobalSuspenseFallbackContext,
} from '../../App/GlobalSuspenseFallback'

const planQuery = graphql`
  query PlanRootServerQuery(
    $userId: ID!
    $includeUser: Boolean!
    $targetCount: Int!
    $slug: String
  ) {
    ...WithUser_query

    user(userId: $userId) @include(if: $includeUser) {
      plan(slug: $slug) {
        id
        isMain
        label
        slug
        addedToServerAt
        sortTime
        isDated
        lastSyncAt
        reverseHeadIndex
        planParamsPostBase(targetCount: $targetCount) {
          id
          params
          change
        }
      }
    }
  }
`

type Props = {
  src: { type: 'serverMain' } | { type: 'serverAlt'; slug: string }
  pdfReportInfo: SimulationParams['pdfReportInfo']
}

export const PlanRootServer = React.memo((props: Props) => {
  const { userId, includeUser } = useUserGQLArgs()
  const slug = props.src.type === 'serverAlt' ? props.src.slug : null
  const { setGlobalSuspend } = useGlobalSuspenseFallbackContext()
  const [queryRef, loadQuery] = useQueryLoader<PlanRootServerQuery>(planQuery)

  // Sync doesn't update Relay's store. Fetch fresh data on entry and explicit
  // reloads, but reuse the same request across Suspense retries.
  const reload = useCallback(() => {
    loadQuery(
      { userId, includeUser, targetCount: TARGET_UNDO_DEPTH + 1, slug },
      { fetchPolicy: 'network-only' },
    )
  }, [loadQuery, userId, includeUser, slug])
  useEffect(reload, [reload])

  if (!queryRef) return null
  return (
    <Suspense
      fallback={<TriggerSuspenseFallback setGlobalSuspend={setGlobalSuspend} />}
    >
      <LoadedPlan
        key={queryRef.fetchKey}
        {...props}
        queryRef={queryRef}
        reload={reload}
      />
    </Suspense>
  )
})
PlanRootServer.displayName = 'PlanRootServer'

const LoadedPlan = ({
  src,
  pdfReportInfo,
  queryRef,
  reload,
}: Props & {
  queryRef: PreloadedQuery<PlanRootServerQuery>
  reload: () => void
}) => {
  const data = usePreloadedQuery<PlanRootServerQuery>(planQuery, queryRef)
  assert(data.user)
  if (!data.user.plan) {
    assert(src.type === 'serverAlt')
    throw new AppError('404')
  }

  return (
    <WithUser userFragmentOnQueryKey={data}>
      <PlanServerImpl
        plan={data.user.plan}
        planPaths={
          src.type === 'serverMain' ? appPaths.plan : appPaths['alt-plan']
        }
        pdfReportInfo={pdfReportInfo}
        reload={reload}
      />
    </WithUser>
  )
}
