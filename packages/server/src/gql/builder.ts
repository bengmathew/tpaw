import SchemaBuilder from '@pothos/core'
import PrismaPlugin from '@pothos/plugin-prisma'
import {
  type default as PrismaTypes,
  getDatamodel,
} from '@pothos/plugin-prisma/generated'
import ScopeAuthPlugin from '@pothos/plugin-scope-auth'
import { Clients } from '../Clients.js'
// import { NotFoundError } from '../impl/Common/NotFoundError.js'
import { ConcurrentChangeError } from '../impl/Common/ConcurrentChangeError.js'
import { Success } from '../impl/Common/Success.js'
import { UserSuccessResult } from '../impl/Common/UserSuccessResult.js'
import { Context } from './Context.js'
import { PlanParamsChangePatched } from './GQLUser/GQLUserPlan/PatchPlanParams.js'

export const builder = new SchemaBuilder<{
  Context: Context
  DefaultFieldNullability: false
  DefaultInputFieldRequiredness: true
  Objects: {
    Success: Success
    // NotFoundError: NotFoundError
    ConcurrentChangeError: ConcurrentChangeError
    UserSuccessResult: UserSuccessResult
    PlanParamsChangePatched: PlanParamsChangePatched
  }
  PrismaTypes: PrismaTypes
  AuthScopes: {
    user: boolean
    admin: boolean
  }
}>({
  defaultFieldNullability: false,
  defaultInputFieldRequiredness: true,
  plugins: [ScopeAuthPlugin, PrismaPlugin],
  scopeAuth: {
    authScopes: (context) => ({
      user: context.user !== null,
      admin: false,
    }),
  },
  prisma: {
    client: Clients.prisma,
    dmmf: getDatamodel(),
    filterConnectionTotalCount: true,
  },
})

builder.queryType()
builder.mutationType()
builder.queryField('time', (t) => t.float({ resolve: () => Date.now() }))
builder.queryField('ping', (t) => t.string({ resolve: () => 'pong' }))
builder.queryField('crash', (t) =>
  t.string({
    resolve: () => {
      throw new Error('Crash!')
    },
  }),
)
builder.mutationField('crash', (t) =>
  t.field({
    type: 'Success',
    resolve: async () => {
      throw new Error('Crash!')
    },
  }),
)
