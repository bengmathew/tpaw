import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createPrismaAdapter } from '../dist/Utils/PrismaAdapter.js'

const connectionString = 'postgresql://test:secret@localhost/test'
const inspectAdapter = async (url, check) => {
  // Creating the pool does not open a database connection.
  const adapter = await createPrismaAdapter(url).connect()
  try {
    const pool = adapter.underlyingDriver()
    check(pool.options, adapter.getConnectionInfo(), pool.Client)
  } finally {
    await adapter.dispose()
  }
}

test('the adapter has explicit, bounded pool defaults', async () => {
  await inspectAdapter(connectionString, (pool, info) => {
    assert.equal(pool.connectionString, connectionString)
    assert.equal(pool.max, 10)
    assert.equal(pool.connectionTimeoutMillis, 10_000)
    assert.equal(pool.idleTimeoutMillis, 300_000)
    assert.equal(pool.maxLifetimeSeconds, 0)
    assert.equal(info.schemaName, 'public')
  })
})

test('Prisma URL options are translated to adapter and pool settings', async () => {
  const url = `${connectionString}?schema=other&connection_limit=3&pool_timeout=12&connect_timeout=4&max_idle_connection_lifetime=20&max_connection_lifetime=60`
  await inspectAdapter(url, (pool, info) => {
    assert.equal(info.schemaName, 'other')
    assert.equal(pool.max, 3)
    assert.equal(pool.connectionTimeoutMillis, 12_000)
    assert.equal(pool.idleTimeoutMillis, 20_000)
    assert.equal(pool.maxLifetimeSeconds, 60)
  })
})

test('connect_timeout is used when pool_timeout is not specified', async () => {
  await inspectAdapter(`${connectionString}?connect_timeout=4`, (pool) => {
    assert.equal(pool.connectionTimeoutMillis, 4_000)
  })
})

test('explicit zero disables connection and idle timeouts', async () => {
  await inspectAdapter(
    `${connectionString}?pool_timeout=0&max_idle_connection_lifetime=0`,
    (pool) => {
      assert.equal(pool.connectionTimeoutMillis, 0)
      assert.equal(pool.idleTimeoutMillis, 0)
    },
  )
})

test('socket and TLS options stay in the connection string for pg to parse', async () => {
  const url = `${connectionString}?host=%2Fcloudsql%2Fproject%3Aregion%3Ainstance&sslmode=disable`
  await inspectAdapter(url, (pool, _info, Client) => {
    assert.equal(pool.connectionString, url)
    assert.equal(pool.ssl, undefined)
    const client = new Client(pool)
    assert.equal(client.host, '/cloudsql/project:region:instance')
    assert.equal(client.ssl, false)
  })
})

for (const host of [
  '/cloudsql/project:region:instance',
  '%2Fcloudsql%2Fproject%3Aregion%3Ainstance',
]) {
  test(`Cloud SQL host=${host} overrides localhost without changing the database`, async () => {
    const url = `postgresql://apiserver:test%40password@localhost/postgres?schema=public&host=${host}`
    await inspectAdapter(url, (pool, info, Client) => {
      // Construct the pool's actual driver client, without connecting to Cloud SQL.
      const client = new Client(pool)
      assert.equal(client.host, '/cloudsql/project:region:instance')
      assert.equal(client.connectionParameters.isDomainSocket, true)
      assert.equal(client.database, 'postgres')
      assert.equal(client.user, 'apiserver')
      assert.equal(client.password, 'test@password')
      assert.equal(info.schemaName, 'public')
    })
  })
}

test('invalid pool options fail without exposing credentials', () => {
  for (const option of [
    'connection_limit=0',
    'connection_limit=abc',
    'pool_timeout=-1',
    'connect_timeout=1.5',
    'max_idle_connection_lifetime=',
    'max_connection_lifetime=Infinity',
  ]) {
    assert.throws(() => createPrismaAdapter(`${connectionString}?${option}`), {
      message: `Invalid PostgreSQL connection option: ${option.split('=')[0]}`,
    })
  }
})
