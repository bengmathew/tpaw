import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { registerHooks } from 'node:module'
import { beforeEach, mock, test } from 'node:test'
import { getFullDatedDefaultPlanParams } from '@tpaw/common'
import { graphql, lexicographicSortSchema, printSchema } from 'graphql'

// Load the real schema and generated datamodel, but stub database/cloud clients.
// No local environment file or database connection is needed.
const ownerId = 'test-owner'
const planId = '11111111-1111-4111-8111-111111111111'
let plan
let user
const calls = {
  userFind: mock.fn(async () => user),
  plansFind: mock.fn(async () => [plan]),
  planFind: mock.fn(async () => plan),
  planUpdate: mock.fn(async ({ data }) => Object.assign(plan, data)),
  linkFind: mock.fn(async () => null),
  linkCreate: mock.fn(async ({ data }) => data),
  transaction: mock.fn(async (fn) => fn(prisma)),
}
const prisma = {
  user: { findUniqueOrThrow: calls.userFind },
  planWithHistory: {
    findMany: calls.plansFind,
    findUniqueOrThrow: calls.planFind,
    update: calls.planUpdate,
  },
  linkBasedPlan: { findUnique: calls.linkFind, create: calls.linkCreate },
  $transaction: calls.transaction,
}
const clientsURL = new URL('../dist/Clients.js', import.meta.url).href
const configURL = new URL('../dist/Config.js', import.meta.url).href
globalThis.gqlTestClients = { prisma }
const hooks = registerHooks({
  load(url, context, nextLoad) {
    if (url === clientsURL) {
      return {
        format: 'module',
        source: 'export const Clients = globalThis.gqlTestClients',
        shortCircuit: true,
      }
    }
    if (url === configURL) {
      return {
        format: 'module',
        source: `
          import { getAppPaths } from '@tpaw/common'
          export const Config = {
            frontend: { paths: getAppPaths(new URL('https://website.test')) },
            printServer: { url: 'https://print.test' },
            interServerToken: 'test-token',
            debug: { authHeader: 'Basic test-credentials' },
          }
        `,
        shortCircuit: true,
      }
    }
    return nextLoad(url, context)
  },
})
let schema
let builder
try {
  ;({ schema } = await import('../dist/gql/schema.js'))
  ;({ builder } = await import('../dist/gql/builder.js'))
} finally {
  hooks.deregister()
  delete globalThis.gqlTestClients
}

beforeEach(() => {
  for (const fn of Object.values(calls)) fn.mock.resetCalls()
  user = {
    id: ownerId,
    nonPlanParams: {},
    nonPlanParamsLastUpdatedAt: new Date(0),
  }
  plan = {
    userId: ownerId,
    planId,
    label: null,
    slug: 'test-plan',
    isMain: false,
  }
})

const contextFor = (id) => ({ user: id ? { id } : null, sessionId: null })
const execute = (source, variables = {}, id = null) =>
  graphql({
    schema,
    source,
    variableValues: variables,
    contextValue: contextFor(id),
  })
const dataOf = (result) => {
  assert.equal(result.errors, undefined)
  return JSON.parse(JSON.stringify(result.data))
}
const assertForbidden = (result) => {
  assert.ok(result.errors?.length)
  for (const error of result.errors) {
    assert.equal(error.originalError?.name, 'ForbiddenError', error.message)
  }
}

test('schema matches the checked-in client contract exactly', async () => {
  const expected = await readFile(
    new URL('../generated/schema.graphql', import.meta.url),
    'utf8',
  )
  assert.equal(printSchema(lexicographicSortSchema(schema)), expected)
})

test('public query and nullable missing link work without authentication', async () => {
  assert.deepEqual(
    dataOf(await execute('{ ping linkBasedPlan(linkId: "missing") { id } }')),
    {
      ping: 'pong',
      linkBasedPlan: null,
    },
  )
  assert.deepEqual(calls.linkFind.mock.calls[0].arguments[0].where, {
    id: 'missing',
  })
})

test('required variables and ID coercion reject invalid input before database access', async () => {
  const query = 'query User($id: ID!) { user(userId: $id) { id } }'
  for (const variables of [{}, { id: null }, { id: {} }]) {
    const result = await execute(query, variables, ownerId)
    assert.equal(result.data, undefined)
    assert.ok(result.errors?.length)
  }
  assert.equal(calls.userFind.mock.callCount(), 0)
})

test('numeric ID variables are coerced to strings', async () => {
  user.id = '123'
  const result = await execute(
    'query User($id: ID!) { user(userId: $id) { id } }',
    { id: 123 },
    '123',
  )
  assert.deepEqual(dataOf(result), { user: { id: '123' } })
  assert.deepEqual(calls.userFind.mock.calls[0].arguments[0].where, {
    id: '123',
  })
})

test('owners can read their user and nested plans, including nullable labels', async () => {
  const result = await execute(
    'query User($id: ID!) { user(userId: $id) { id plans { id label } } }',
    { id: ownerId },
    ownerId,
  )
  assert.deepEqual(dataOf(result), {
    user: { id: ownerId, plans: [{ id: planId, label: null }] },
  })
  assert.deepEqual(calls.plansFind.mock.calls[0].arguments[0].where, {
    userId: ownerId,
  })
})

for (const [label, id] of [
  ['anonymous', null],
  ['another user', 'another-user'],
]) {
  test(`${label} cannot read a user's fields or nested plans`, async () => {
    const result = await execute(
      'query User($id: ID!) { user(userId: $id) { id nonPlanParams plans { id } } }',
      { id: ownerId },
      id,
    )
    assertForbidden(result)
    assert.equal(result.data, null)
    assert.equal(calls.plansFind.mock.callCount(), 0)
  })
}

test('plan ownership is enforced independently of the parent user', async () => {
  plan.userId = 'another-user'
  const result = await execute(
    'query User($id: ID!) { user(userId: $id) { plan(planId: "test-plan") { id } } }',
    { id: ownerId },
    ownerId,
  )
  assertForbidden(result)
  assert.equal(result.data.user.plan, null)
  assert.deepEqual(result.errors[0].path, ['user', 'plan', 'id'])
})

const protectedMutations = [
  ['userMergeFromClient', 'UserMergeFromClientInput', {}],
  ['userPlanCopy', 'UserPlanCopyInput', { planId, label: 'Copy' }],
  [
    'userPlanCreate',
    'UserPlanCreateInput',
    { label: 'New', plan: { planParamsHistory: [], reverseHeadIndex: 0 } },
  ],
  ['userPlanDelete', 'UserPlanDeleteInput', { planId }],
  [
    'userPlanReset',
    'UserPlanResetInput',
    { planId, lastSyncAt: 0, planParams: '{}' },
  ],
  ['userPlanSetAsMain', 'UserPlanSetAsMainInput', { planId }],
  [
    'userPlanSync',
    'UserPlanSyncInput',
    { planId, lastSyncAt: 0, cutAfterId: '', reverseHeadIndex: 0, add: [] },
  ],
  ['userPlanUpdate', 'UserPlanUpdateInput', { planId, setLabel: 'Updated' }],
  [
    'userSetNonPlanParams',
    'UserSetNonPlanParamsInput',
    { lastUpdatedAt: 0, nonPlanParams: '{}' },
  ],
]
for (const [field, inputType, input] of protectedMutations) {
  for (const [label, id] of [
    ['anonymous', null],
    ['another user', 'another-user'],
  ]) {
    test(`${label} cannot execute ${field} or reach its database operations`, async () => {
      const result = await execute(
        `mutation Update($input: ${inputType}!) { ${field}(input: $input) { __typename } }`,
        { input: { ...input, userId: ownerId } },
        id,
      )
      assertForbidden(result)
      assert.equal(result.data, null)
      for (const fn of Object.values(calls))
        assert.equal(fn.mock.callCount(), 0)
    })
  }
}

test('owner can update a plan through the Prisma mutation and transaction', async () => {
  const result = await execute(
    'mutation Update($input: UserPlanUpdateInput!) { userPlanUpdate(input: $input) { id label } }',
    { input: { userId: ownerId, planId, setLabel: 'Updated' } },
    ownerId,
  )
  assert.deepEqual(dataOf(result), {
    userPlanUpdate: { id: planId, label: 'Updated' },
  })
  assert.equal(calls.transaction.mock.callCount(), 1)
  assert.equal(calls.planUpdate.mock.callCount(), 1)
  assert.deepEqual(calls.planUpdate.mock.calls[0].arguments[0].where, {
    userId_planId: { userId: ownerId, planId },
  })
})

test('public link creation still works through the Prisma plugin', async () => {
  const params = getFullDatedDefaultPlanParams(1700000000000, 'UTC')
  const result = await execute(
    'mutation Create($input: CreateLinkBasedPlanInput!) { createLinkBasedPlan(input: $input) { id params } }',
    { input: { params: JSON.stringify(params) } },
  )
  const { createLinkBasedPlan: created } = dataOf(result)
  assert.match(created.id, /^[A-Za-z0-9]{32}$/)
  assert.deepEqual(JSON.parse(created.params), params)
  assert.equal(calls.linkCreate.mock.callCount(), 1)
})

test('named user and admin scopes preserve their existing behavior', async () => {
  await builder.runAuthScopes(contextFor(ownerId), { user: true })
  await assert.rejects(
    async () => builder.runAuthScopes(contextFor(null), { user: true }),
    { name: 'ForbiddenError' },
  )
  await assert.rejects(
    async () => builder.runAuthScopes(contextFor(ownerId), { admin: true }),
    { name: 'ForbiddenError' },
  )
})

test('non-null resolver errors still propagate to the root', async () => {
  const result = await execute('{ ping crash }')
  assert.equal(result.data, null)
  assert.equal(result.errors[0].message, 'Crash!')
  assert.deepEqual(result.errors[0].path, ['crash'])
})

const generatePDF = (input) =>
  execute(
    `mutation ($input: GeneratePDFReportInput!) {
      generatePDFReport(input: $input) { pdfBase64 }
    }`,
    { input },
  )

test('PDF reports only open our own print page and return the PDF', async (t) => {
  const pdf = Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00, 0xff])
  const fetchMock = t.mock.method(globalThis, 'fetch', async () => {
    return new Response(pdf)
  })
  const params = JSON.stringify({ label: 'a&b=c#d https://evil.test/?x=1 é' })

  const data = dataOf(await generatePDF({ params }))
  assert.deepEqual(Buffer.from(data.generatePDFReport.pdfBase64, 'base64'), pdf)

  const [printURL, request] = fetchMock.mock.calls[0].arguments
  assert.equal(`${printURL}`, 'https://print.test/print')
  assert.equal(
    request.headers.Authorization,
    'Basic test-credentials, Bearer test-token',
  )
  const { url, ...rest } = JSON.parse(request.body)
  const { origin, pathname, search, hash } = new URL(url)
  assert.equal(origin, 'https://website.test')
  assert.equal(pathname, '/server-side-print')
  assert.equal(search, '')
  // This is how ServerSidePrint.tsx reads it.
  assert.equal(new URLSearchParams(hash.slice(1)).get('params'), params)
  assert.deepEqual(rest, {
    auth: 'test-credentials',
    viewportWidth: 1500,
    viewportHeight: 1000,
    devicePixelRatio: 2,
  })
})

test('PDF reports reject a URL from the client', async (t) => {
  const fetchMock = t.mock.method(globalThis, 'fetch')
  const result = await generatePDF({ params: '{}', url: 'https://evil.test' })
  assert.match(result.errors[0].message, /unknown field "url"/)
  assert.equal(fetchMock.mock.callCount(), 0)
})

test('PDF reports fail if the print server fails', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => {
    return new Response('Forbidden', { status: 403 })
  })
  const result = await generatePDF({ params: '{}' })
  assert.equal(result.errors.length, 1)
})
