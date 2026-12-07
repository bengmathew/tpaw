import { loadEnvFile } from 'node:process'
import { defineConfig } from 'prisma/config'

try {
  loadEnvFile()
} catch (error) {
  if (
    !(error instanceof Error) ||
    !('code' in error) ||
    error.code !== 'ENOENT'
  ) {
    throw error
  }
}

const databaseURL = process.env['DATABASE_URL']

export default defineConfig({
  schema: 'prisma/schema.prisma',
  migrations: { path: 'prisma/migrations' },
  // Generation needs no database credentials; database commands require a URL.
  datasource: databaseURL ? { url: databaseURL } : undefined,
})
