import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { beforeEach, mock, test } from 'node:test'
import { Prisma } from '../dist/generated/prisma/client.js'

const attempts = []
const clients = {
  prisma: {
    $transaction: async (fn, options) => {
      const tx = { attempt: attempts.length + 1 }
      attempts.push({ tx, options })
      return fn(tx)
    },
  },
}

// Exercise the real retry helper without initializing database or cloud clients.
const clientsURL = new URL('../dist/Clients.js', import.meta.url).href
globalThis.prismaTransactionTestClients = clients
const hooks = registerHooks({
  load(url, context, nextLoad) {
    if (url === clientsURL) {
      return {
        format: 'module',
        source:
          'export const Clients = globalThis.prismaTransactionTestClients',
        shortCircuit: true,
      }
    }
    return nextLoad(url, context)
  },
})
let serialTransaction
try {
  ;({ serialTransaction } = await import('../dist/Utils/PrismaTransaction.js'))
} finally {
  hooks.deregister()
  delete globalThis.prismaTransactionTestClients
}

beforeEach(() => {
  attempts.length = 0
})

const knownError = (code) =>
  new Prisma.PrismaClientKnownRequestError('Test error', {
    code,
    clientVersion: Prisma.prismaVersion.client,
  })
const assertOptions = (timeout) => {
  for (const { options } of attempts) {
    assert.deepEqual(options, {
      isolationLevel: Prisma.TransactionIsolationLevel.Serializable,
      timeout,
    })
  }
}

test('successful transactions return the callback result without retrying', async () => {
  const expected = { success: true }
  const onConflict = mock.fn()
  const fn = mock.fn(async () => expected)

  assert.equal(await serialTransaction(fn, { onConflict }), expected)
  assert.equal(attempts.length, 1)
  assert.equal(fn.mock.calls[0].arguments[0], attempts[0].tx)
  assert.equal(onConflict.mock.callCount(), 0)
  assertOptions(undefined)
})

test('every retry preserves the custom timeout and conflict callback', async () => {
  const conflict = knownError('P2034')
  const onConflict = mock.fn()
  const options = {
    retries: 2,
    timeout: 30_000,
    onConflict,
    label: 'copy-plan',
  }
  const fn = mock.fn(async (tx) => {
    if (tx.attempt < 3) throw conflict
    return 'copied'
  })

  assert.equal(await serialTransaction(fn, options), 'copied')
  assert.equal(attempts.length, 3)
  assert.equal(onConflict.mock.callCount(), 2)
  assert.equal(new Set(fn.mock.calls.map(({ arguments: [tx] }) => tx)).size, 3)
  assertOptions(30_000)
  assert.equal(options.retries, 2)
})

test('the default retry budget stops after four attempts and rethrows the error', async () => {
  const conflict = knownError('P2034')
  const onConflict = mock.fn()

  await assert.rejects(
    () =>
      serialTransaction(
        async () => {
          throw conflict
        },
        { timeout: 30_000, onConflict },
      ),
    (error) => error === conflict,
  )
  assert.equal(attempts.length, 4)
  assert.equal(onConflict.mock.callCount(), 3)
  assertOptions(30_000)
})

test('zero retries immediately propagates a conflict without calling onConflict', async () => {
  const conflict = knownError('P2034')
  const onConflict = mock.fn()

  await assert.rejects(
    () =>
      serialTransaction(
        async () => {
          throw conflict
        },
        { retries: 0, onConflict },
      ),
    (error) => error === conflict,
  )
  assert.equal(attempts.length, 1)
  assert.equal(onConflict.mock.callCount(), 0)
})

for (const [name, error] of [
  ['a different Prisma error', knownError('P2002')],
  ['an ordinary error', new Error('Failed')],
  [
    'a non-Prisma error carrying P2034',
    Object.assign(new Error('Failed'), { code: 'P2034' }),
  ],
]) {
  test(`${name} is not retried`, async () => {
    const onConflict = mock.fn()

    await assert.rejects(
      () =>
        serialTransaction(
          async () => {
            throw error
          },
          { onConflict },
        ),
      (caught) => caught === error,
    )
    assert.equal(attempts.length, 1)
    assert.equal(onConflict.mock.callCount(), 0)
  })
}

test('a non-conflict error after a retry stops further attempts', async () => {
  const conflict = knownError('P2034')
  const failure = knownError('P2025')
  const onConflict = mock.fn()

  await assert.rejects(
    () =>
      serialTransaction(
        async (tx) => {
          throw tx.attempt === 1 ? conflict : failure
        },
        { timeout: 30_000, onConflict },
      ),
    (error) => error === failure,
  )
  assert.equal(attempts.length, 2)
  assert.equal(onConflict.mock.callCount(), 1)
  assertOptions(30_000)
})
