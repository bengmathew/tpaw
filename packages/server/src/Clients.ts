import { Logging } from '@google-cloud/logging'
import { Storage } from '@google-cloud/storage'
import { applicationDefault, initializeApp, type App } from 'firebase-admin/app'
import { getAuth } from 'firebase-admin/auth'
import postmark from 'postmark'
import { Config } from './Config.js'
import { PrismaClient } from './generated/prisma/client.js'
import { createPrismaAdapter } from './Utils/PrismaAdapter.js'

export class Clients {
  private static _prisma: PrismaClient | null = null
  static get prisma() {
    if (!this._prisma) {
      const prisma = new PrismaClient({
        adapter: createPrismaAdapter(Config.google.sql.databaseURL),
        log: [
          { emit: 'event', level: 'error' },
          { emit: 'event', level: 'warn' },
          { emit: 'event', level: 'query' },
        ],
      })
      // prisma.$on('error', (e) => {
      //   Sentry.captureMessage(JSON.stringify(e))
      // })
      // prisma.$on('warn', (e) => {
      //   Sentry.captureMessage(JSON.stringify(e))
      // })
      this._prisma = prisma
    }
    return this._prisma
  }

  private static _postmark: postmark.ServerClient | null = null
  static get postmark() {
    if (!this._postmark)
      this._postmark = new postmark.ServerClient(Config.postmark.apiToken)
    return this._postmark
  }

  private static _firebase: App | null = null
  static get firebaseAuth() {
    if (!this._firebase)
      this._firebase = initializeApp({
        credential: applicationDefault(),
      })
    return getAuth(this._firebase)
  }

  private static _gcs: Storage | null = null
  static get gcs() {
    if (!this._gcs) this._gcs = new Storage()
    return this._gcs
  }

  private static _logging: Logging | null = null
  static get logging() {
    if (!this._logging) this._logging = new Logging()
    return this._logging
  }
}
