import {
  faDownload,
  faFilePdf,
  faSpinnerThird,
} from '@fortawesome/pro-solid-svg-icons'
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome'
import { assert, block, noCase } from '@tpaw/common'
import React, { useEffect, useRef, useState } from 'react'
import { useMutation } from 'react-relay'
import { graphql } from 'relay-runtime'
import { useDefaultErrorHandlerForNetworkCall } from '../../../App/GlobalErrorBoundary'
import { mainPlanColors } from '../../Plan/UsePlanColors'
import {
  PlanPrintViewArgs,
  PlanPrintViewArgsServerSide,
  PlanPrintViewSettingsClientSide,
} from './PlanPrintViewArgs'
import { PlanPrintViewGenerateGeneratePDFReportMutation } from './__generated__/PlanPrintViewGenerateGeneratePDFReportMutation.graphql'

export const PlanPrintViewGenerate = React.memo(
  ({
    linkToEmbed,
    fixedArgs,
    settings,
  }: {
    linkToEmbed: { isProcessing: boolean; link: string | null }
    fixedArgs: PlanPrintViewArgs['fixed']
    settings: PlanPrintViewSettingsClientSide
  }) => {
    const { defaultErrorHandlerForNetworkCall } =
      useDefaultErrorHandlerForNetworkCall()

    const [state, setState] = useState<
      | { type: 'idle' }
      | { type: 'waitingForLinkToEmbed' }
      | { type: 'generating' }
      | { type: 'generated'; pdfURL: string }
    >({ type: 'idle' })

    const [commit] =
      useMutation<PlanPrintViewGenerateGeneratePDFReportMutation>(graphql`
        mutation PlanPrintViewGenerateGeneratePDFReportMutation(
          $input: GeneratePDFReportInput!
        ) {
          generatePDFReport(input: $input) {
            pdfBase64
          }
        }
      `)

    const cleanupRef = useRef<null | (() => void)>(null)

    const handleGenerateEvent = (linkToEmbed: string | null) => {
      const params: PlanPrintViewArgsServerSide = {
        fixed: fixedArgs,
        settings: {
          isServerSidePrint: true,
          pageSize: settings.pageSize,
          linkToEmbed,
          alwaysShowAllMonths: settings.alwaysShowAllMonths,
        },
      }
      const { dispose } = commit({
        variables: { input: { params: JSON.stringify(params) } },
        onCompleted: ({ generatePDFReport: { pdfBase64 } }) => {
          assert(cleanupRef.current)
          cleanupRef.current = null
          const binary = atob(pdfBase64)
          const bytes = new Uint8Array(binary.length)
          for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
          const blob = new Blob([bytes], { type: 'application/pdf' })
          setState({ type: 'generated', pdfURL: URL.createObjectURL(blob) })
        },
        onError: (e) => {
          defaultErrorHandlerForNetworkCall({
            toast: 'Error generating PDF report.',
            e,
          })
          assert(cleanupRef.current)
          cleanupRef.current = null
          setState({ type: 'idle' })
        },
      })
      assert(!cleanupRef.current)
      cleanupRef.current = dispose
      setState({ type: 'generating' })
    }
    const handleGenerateEventRef = React.useRef(handleGenerateEvent)
    handleGenerateEventRef.current = handleGenerateEvent

    useEffect(() => {
      if (state.type === 'waitingForLinkToEmbed' && !linkToEmbed.isProcessing)
        handleGenerateEventRef.current(linkToEmbed.link)
    }, [linkToEmbed.isProcessing, linkToEmbed.link, state.type])

    useEffect(() => {
      cleanupRef.current?.()
      cleanupRef.current = null
      setState({ type: 'idle' })
    }, [settings])

    useEffect(() => {
      return () => {
        cleanupRef.current?.()
      }
    }, [])

    const pdfURL = state.type === 'generated' ? state.pdfURL : null
    useEffect(() => {
      if (!pdfURL) return
      return () => URL.revokeObjectURL(pdfURL)
    }, [pdfURL])

    const planColors = mainPlanColors

    return (
      <div
        className="fixed bottom-5 right-5 rounded-[10px] custom-shadow-md-dark"
        style={{
          backgroundColor: planColors.shades.main[12].hex,
          color: planColors.shades.light[3].hex,
        }}
      >
        {block(() => {
          switch (state.type) {
            case 'idle':
              return (
                <button
                  className="text-lg flex items-center justify-center gap-x-2 py-3 px-4 w-full "
                  onClick={() => {
                    if (linkToEmbed.isProcessing) {
                      cleanupRef.current?.()
                      cleanupRef.current = null
                      setState({ type: 'waitingForLinkToEmbed' })
                    } else {
                      handleGenerateEvent(linkToEmbed.link)
                    }
                  }}
                >
                  <FontAwesomeIcon icon={faFilePdf} />
                  Generate PDF
                </button>
              )
            case 'generating':
            case 'waitingForLinkToEmbed':
              return (
                <div className="relative px-4 py-2 w-full">
                  <h2 className="text-lg flex gap-x-2 items-center">
                    <FontAwesomeIcon
                      className="fa-spin"
                      icon={faSpinnerThird}
                    />
                    Generating
                  </h2>
                  <p className="font-font2 lighten text-xs">
                    This may take a few seconds
                  </p>
                </div>
              )
            case 'generated':
              return (
                <a
                  className="text-lg flex items-center justify-center gap-x-2 py-3 px-4 w-full"
                  href={state.pdfURL}
                  download="TPAW Planner Report.pdf"
                >
                  <FontAwesomeIcon icon={faDownload} />
                  Download PDF
                </a>
              )
            default:
              noCase(state)
          }
        })}
      </div>
    )
  },
)
