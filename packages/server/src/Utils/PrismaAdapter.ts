import { PrismaPg } from '@prisma/adapter-pg'

export const createPrismaAdapter = (databaseURL: string) => {
  const params = new URL(databaseURL).searchParams
  const numberParam = (name: string, fallback: number, minimum = 0) => {
    const value = params.get(name)
    if (value === null) return fallback
    const number = Number(value)
    if (
      value.trim() === '' ||
      !Number.isSafeInteger(number) ||
      number < minimum
    )
      throw new Error(`Invalid PostgreSQL connection option: ${name}`)
    return number
  }

  // pg does not interpret Prisma's schema or pool URL parameters. Its timeout
  // covers both connection setup and pool checkout; an explicit pool timeout wins.
  const timeoutSeconds = numberParam(
    'pool_timeout',
    numberParam('connect_timeout', 10),
  )
  return new PrismaPg(
    {
      connectionString: databaseURL,
      max: numberParam('connection_limit', 10, 1),
      connectionTimeoutMillis: timeoutSeconds * 1_000,
      idleTimeoutMillis:
        numberParam('max_idle_connection_lifetime', 300) * 1_000,
      maxLifetimeSeconds: numberParam('max_connection_lifetime', 0),
    },
    { schema: params.get('schema') ?? 'public' },
  )
}
