import { API } from '@tpaw/common'
import { randomInt } from 'node:crypto'
import { Clients } from '../../Clients.js'
import { builder } from '../builder.js'

const linkIdCharacters =
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'

const Input = builder.inputType('CreateLinkBasedPlanInput', {
  fields: (t) => ({ params: t.string() }),
})

builder.mutationField('createLinkBasedPlan', (t) =>
  t.prismaField({
    type: 'LinkBasedPlan',
    args: { input: t.arg({ type: Input }) },
    resolve: async (query, _, { input }) => {
      const { params } = API.CreateLinkBasedPlan.check(input).force()
      return await Clients.prisma.linkBasedPlan.create({
        ...query,
        data: {
          id: Array.from({ length: 32 }, () =>
            linkIdCharacters.charAt(randomInt(linkIdCharacters.length)),
          ).join(''),
          createdAt: new Date(),
          params: params,
        },
      })
    },
  }),
)
