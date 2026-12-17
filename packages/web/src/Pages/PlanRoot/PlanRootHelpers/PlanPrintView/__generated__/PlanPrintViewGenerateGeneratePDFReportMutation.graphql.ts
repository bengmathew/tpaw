/**
 * @generated SignedSource<<a5d2b837fb836f28cbad77203d4910d8>>
 * @lightSyntaxTransform
 */

/* tslint:disable */
/* eslint-disable */
// @ts-nocheck

import { ConcreteRequest } from 'relay-runtime';
export type GeneratePDFReportInput = {
  params: string;
};
export type PlanPrintViewGenerateGeneratePDFReportMutation$variables = {
  input: GeneratePDFReportInput;
};
export type PlanPrintViewGenerateGeneratePDFReportMutation$data = {
  readonly generatePDFReport: {
    readonly pdfBase64: string;
  };
};
export type PlanPrintViewGenerateGeneratePDFReportMutation = {
  response: PlanPrintViewGenerateGeneratePDFReportMutation$data;
  variables: PlanPrintViewGenerateGeneratePDFReportMutation$variables;
};

const node: ConcreteRequest = (function(){
var v0 = [
  {
    "defaultValue": null,
    "kind": "LocalArgument",
    "name": "input"
  }
],
v1 = [
  {
    "alias": null,
    "args": [
      {
        "kind": "Variable",
        "name": "input",
        "variableName": "input"
      }
    ],
    "concreteType": "GeneratePDFReportOutput",
    "kind": "LinkedField",
    "name": "generatePDFReport",
    "plural": false,
    "selections": [
      {
        "alias": null,
        "args": null,
        "kind": "ScalarField",
        "name": "pdfBase64",
        "storageKey": null
      }
    ],
    "storageKey": null
  }
];
return {
  "fragment": {
    "argumentDefinitions": (v0/*:: as any*/),
    "kind": "Fragment",
    "metadata": null,
    "name": "PlanPrintViewGenerateGeneratePDFReportMutation",
    "selections": (v1/*:: as any*/),
    "type": "Mutation",
    "abstractKey": null
  },
  "kind": "Request",
  "operation": {
    "argumentDefinitions": (v0/*:: as any*/),
    "kind": "Operation",
    "name": "PlanPrintViewGenerateGeneratePDFReportMutation",
    "selections": (v1/*:: as any*/)
  },
  "params": {
    "cacheID": "fc6d46193007209fbad2ef88c0db2ae1",
    "id": null,
    "metadata": {},
    "name": "PlanPrintViewGenerateGeneratePDFReportMutation",
    "operationKind": "mutation",
    "text": "mutation PlanPrintViewGenerateGeneratePDFReportMutation(\n  $input: GeneratePDFReportInput!\n) {\n  generatePDFReport(input: $input) {\n    pdfBase64\n  }\n}\n"
  }
};
})();

(node as any).hash = "8b60cf1c09e5e3cddcf4c9ebb23d217b";

export default node;
