import { API, assert, fGet } from '@tpaw/common'
import _ from 'lodash'
import { Config } from '../../Config.js'
import { builder } from '../builder.js'

const Input = builder.inputType('GeneratePDFReportInput', {
  fields: (t) => ({ params: t.string() }),
})

const Output = builder
  .objectRef<{ type: 'GeneratePDFReportOutput'; pdfBase64: string }>(
    'GeneratePDFReportOutput',
  )
  .implement({
    fields: (t) => ({
      pdfBase64: t.string({ resolve: (value) => value.pdfBase64 }),
    }),
  })

builder.mutationField('generatePDFReport', (t) =>
  t.field({
    type: Output,
    args: { input: t.arg({ type: Input }) },
    resolve: async (__, { input }) => {
      const { params } = API.GeneratePDFReport.check(input).force()
      const pdf = await _getPDFFromPrintServer(params)
      return {
        type: 'GeneratePDFReportOutput' as const,
        pdfBase64: pdf.toString('base64'),
      }
    },
  }),
)

const _getPDFFromPrintServer = async (params: string) => {
  // Build the URL here instead of taking it from the client. This is a public
  // API, and the print server opens whatever URL it is given.
  const url = Config.frontend.paths.serverSidePrint()
  // Fragments stay in the browser, avoiding the CDN's request URL limit.
  url.hash = new URLSearchParams({ params }).toString()

  const { authHeader } = Config.debug
  const start = Date.now()
  const response = await fetch(new URL(`/print`, Config.printServer.url), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: _.compact([
        authHeader,
        `Bearer ${Config.interServerToken}`,
      ]).join(', '),
    },
    body: JSON.stringify({
      url: url.toString(),
      auth: authHeader ? fGet(authHeader.split(' ')[1]) : null,
      viewportWidth: 1500,
      viewportHeight: 1000,
      devicePixelRatio: 2,
    }),
  })
  assert(response.ok)
  const pdf = Buffer.from(await response.arrayBuffer())
  console.log('generatePDFReport', Date.now() - start)
  return pdf
}
