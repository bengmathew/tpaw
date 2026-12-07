import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { registerHooks } from 'node:module'
import { after, before, beforeEach, describe, mock, test } from 'node:test'
import { setTimeout } from 'node:timers/promises'
import {
  getDefaultNonPlanParams,
  getFullDatedDefaultPlanParams,
} from '@tpaw/common'
import { graphql } from 'graphql'
import { createPrismaAdapter } from '../dist/Utils/PrismaAdapter.js'
import { Prisma, PrismaClient } from '../dist/generated/prisma/client.js'

// Never fall back to the application's DATABASE_URL. Use a disposable local
// database whose name starts with tpaw_test_, with prisma db push applied first.
// Then run TEST_DATABASE_URL=... npm run test:prisma. Only test-owned rows change.
const databaseURL = process.env.TEST_DATABASE_URL
describe(
  'Prisma PostgreSQL integration',
  { skip: !databaseURL, timeout: 30_000 },
  () => {
    let prisma
    let schema
    let serialTransaction
    let userPlanSetAsMain
    const userId = `prisma-test-${randomUUID()}`
    const planId = randomUUID()
    const where = { userId_planId: { userId, planId } }
    const timestamp = new Date('2026-01-01T00:00:00.123Z')
    const nonPlanParams = getDefaultNonPlanParams(timestamp.getTime())
    const endingParams = getFullDatedDefaultPlanParams(
      timestamp.getTime(),
      'UTC',
    )
    const queries = []

    before(async () => {
      const url = new URL(databaseURL)
      assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname))
      assert.match(url.pathname, /^\/tpaw_test_[a-zA-Z0-9_]+$/)
      assert.equal(url.searchParams.has('host'), false)
      prisma = new PrismaClient({
        adapter: createPrismaAdapter(databaseURL),
        log: [{ emit: 'event', level: 'query' }],
      })
      prisma.$on('query', (event) => queries.push(event))
      const clientsURL = new URL('../dist/Clients.js', import.meta.url).href
      const configURL = new URL('../dist/Config.js', import.meta.url).href
      globalThis.prismaPostgresTestClients = { prisma }
      const hooks = registerHooks({
        load(url, context, nextLoad) {
          if (url === clientsURL) {
            return {
              format: 'module',
              source:
                'export const Clients = globalThis.prismaPostgresTestClients',
              shortCircuit: true,
            }
          }
          if (url === configURL) {
            return {
              format: 'module',
              source: 'export const Config = {}',
              shortCircuit: true,
            }
          }
          return nextLoad(url, context)
        },
      })
      try {
        ;({ schema } = await import('../dist/gql/schema.js'))
        ;({ serialTransaction } =
          await import('../dist/Utils/PrismaTransaction.js'))
        ;({ userPlanSetAsMain } =
          await import('../dist/gql/GQLUser/GQLUserPlan/Mutations/GQLUserPlanSetAsMain.js'))
      } finally {
        hooks.deregister()
        delete globalThis.prismaPostgresTestClients
      }
    })

    beforeEach(async () => {
      await prisma.user.deleteMany({ where: { id: userId } })
      await prisma.user.create({
        data: {
          id: userId,
          nonPlanParams,
          nonPlanParamsLastUpdatedAt: timestamp,
          clientIANATimezoneName: 'UTC',
          planWithHistory: {
            create: {
              planId,
              isMain: true,
              slug: 'main',
              label: null,
              addedToServerAt: timestamp,
              sortTime: timestamp,
              lastSyncAt: timestamp,
              resetCount: 0,
              endingParams,
              reverseHeadIndex: 0,
            },
          },
        },
      })
    })

    after(async () => {
      if (!prisma) return
      try {
        await prisma.user.deleteMany({ where: { id: userId } })
      } finally {
        await prisma.$disconnect()
      }
    })

    const isPrismaError = (code) => (error) => {
      assert.ok(error instanceof Prisma.PrismaClientKnownRequestError)
      assert.equal(error.code, code)
      return true
    }
    const execute = (source, variables) =>
      graphql({
        schema,
        source,
        variableValues: variables,
        contextValue: { user: { id: userId }, sessionId: null },
      })

    // Both transactions read the same version before either is allowed to write.
    const conflictingUpdate = () => {
      const ready = Promise.withResolvers()
      let reads = 0
      return async (tx) => {
        const plan = await tx.planWithHistory.findUniqueOrThrow({ where })
        reads += 1
        if (reads === 2) ready.resolve()
        await ready.promise
        return tx.planWithHistory.update({
          where,
          data: { resetCount: plan.resetCount + 1 },
        })
      }
    }

    test('JSON, millisecond timestamps, compound keys and Pothos relations round-trip', async () => {
      const plan = await prisma.planWithHistory.findUniqueOrThrow({ where })
      assert.deepEqual(plan.endingParams, endingParams)
      assert.equal(plan.lastSyncAt.getTime(), timestamp.getTime())
      assert.equal(plan.label, null)
      assert.ok(
        queries.some((event) => event.query.includes('PlanWithHistory')),
      )
      const result = await execute(
        'query Read($id: ID!) { user(userId: $id) { id nonPlanParams plans { id label isMain } } }',
        { id: userId },
      )
      assert.equal(result.errors, undefined)
      assert.equal(result.data.user.id, userId)
      assert.deepEqual(
        JSON.parse(result.data.user.nonPlanParams),
        nonPlanParams,
      )
      assert.deepEqual(JSON.parse(JSON.stringify(result.data.user.plans)), [
        { id: planId, label: null, isMain: true },
      ])
    })

    test('unique violations still use the generated P2002 error class', async () => {
      const user = await prisma.user.findUniqueOrThrow({
        where: { id: userId },
      })
      await assert.rejects(
        prisma.user.create({ data: user }),
        isPrismaError('P2002'),
      )
    })

    test('real serializable write conflicts are mapped to P2034', async () => {
      const update = conflictingUpdate()
      const results = await Promise.allSettled([
        prisma.$transaction(update, {
          isolationLevel: 'Serializable',
          timeout: 5_000,
        }),
        prisma.$transaction(update, {
          isolationLevel: 'Serializable',
          timeout: 5_000,
        }),
      ])
      assert.equal(results.filter((x) => x.status === 'fulfilled').length, 1)
      isPrismaError('P2034')(
        results.find((x) => x.status === 'rejected').reason,
      )
    })

    test('the retry helper recovers from a real conflict with a fresh transaction', async () => {
      const update = conflictingUpdate()
      const onConflict = mock.fn()
      const options = { retries: 2, timeout: 30_000, onConflict }
      await Promise.all([
        serialTransaction(update, options),
        serialTransaction(update, options),
      ])
      assert.equal(onConflict.mock.callCount(), 1)
      assert.equal(
        (await prisma.planWithHistory.findUniqueOrThrow({ where })).resetCount,
        2,
      )
    })

    test('a failed set-main mutation rolls back the old main plan update', async () => {
      const onConflict = mock.fn()
      await assert.rejects(
        serialTransaction((tx) => userPlanSetAsMain(tx, userId, randomUUID()), {
          onConflict,
        }),
        isPrismaError('P2025'),
      )
      const plan = await prisma.planWithHistory.findUniqueOrThrow({ where })
      assert.equal(plan.isMain, true)
      assert.equal(plan.sortTime.getTime(), timestamp.getTime())
      assert.equal(onConflict.mock.callCount(), 0)
    })

    test('an expired transaction rolls back writes and is not retried', async () => {
      const onConflict = mock.fn()
      await assert.rejects(
        serialTransaction(
          async (tx) => {
            await tx.planWithHistory.update({
              where,
              data: { resetCount: 100 },
            })
            await setTimeout(300)
          },
          { timeout: 100, onConflict },
        ),
        isPrismaError('P2028'),
      )
      assert.equal(onConflict.mock.callCount(), 0)
      assert.equal(
        (await prisma.planWithHistory.findUniqueOrThrow({ where })).resetCount,
        0,
      )
    })

    test('stale GraphQL writes still return ConcurrentChangeError', async () => {
      const source =
        'mutation Update($input: UserSetNonPlanParamsInput!) { userSetNonPlanParams(input: $input) { __typename } }'
      const input = {
        userId,
        lastUpdatedAt: timestamp.getTime(),
        nonPlanParams: JSON.stringify(nonPlanParams),
      }
      const first = await execute(source, { input })
      assert.equal(first.errors, undefined)
      assert.equal(
        first.data.userSetNonPlanParams.__typename,
        'UserSuccessResult',
      )
      const stale = await execute(source, { input })
      assert.equal(stale.errors, undefined)
      assert.equal(
        stale.data.userSetNonPlanParams.__typename,
        'ConcurrentChangeError',
      )
    })

    test('pool exhaustion times out and the pool remains usable', async () => {
      const url = new URL(databaseURL)
      url.searchParams.set('connection_limit', '1')
      url.searchParams.set('pool_timeout', '1')
      const limited = new PrismaClient({
        adapter: createPrismaAdapter(url.href),
      })
      const acquired = Promise.withResolvers()
      const release = Promise.withResolvers()
      const holding = limited.$transaction(
        async (tx) => {
          await tx.user.findUniqueOrThrow({ where: { id: userId } })
          acquired.resolve()
          await release.promise
        },
        { timeout: 10_000 },
      )
      holding.catch(acquired.reject)
      try {
        await acquired.promise
        await assert.rejects(limited.user.count(), (error) => {
          assert.match(error.message, /timeout|timed out/i)
          return true
        })
      } finally {
        release.resolve()
        try {
          await holding
          await limited.user.findUniqueOrThrow({ where: { id: userId } })
        } finally {
          await limited.$disconnect()
        }
      }
    })
  },
)
