/**
 * @generated SignedSource<<2abe0fbc5b0161c0cfcc64b1e5c2561e>>
 * @lightSyntaxTransform
 */

/* tslint:disable */
/* eslint-disable */
// @ts-nocheck

import { ConcreteRequest } from 'relay-runtime';
export type UseServerHistoryFromStartQuery$variables = {
  baseId: string;
  baseTimestamp: number;
  ianaTimezoneName: string;
  planId: string;
  userId: string;
};
export type UseServerHistoryFromStartQuery$data = {
  readonly user: {
    readonly plan: {
      readonly id: string;
      readonly planParamsPreBase: ReadonlyArray<{
        readonly id: string;
        readonly params: string;
      }>;
    } | null | undefined;
  };
};
export type UseServerHistoryFromStartQuery = {
  response: UseServerHistoryFromStartQuery$data;
  variables: UseServerHistoryFromStartQuery$variables;
};

const node: ConcreteRequest = (function(){
var v0 = {
  "defaultValue": null,
  "kind": "LocalArgument",
  "name": "baseId"
},
v1 = {
  "defaultValue": null,
  "kind": "LocalArgument",
  "name": "baseTimestamp"
},
v2 = {
  "defaultValue": null,
  "kind": "LocalArgument",
  "name": "ianaTimezoneName"
},
v3 = {
  "defaultValue": null,
  "kind": "LocalArgument",
  "name": "planId"
},
v4 = {
  "defaultValue": null,
  "kind": "LocalArgument",
  "name": "userId"
},
v5 = [
  {
    "kind": "Variable",
    "name": "userId",
    "variableName": "userId"
  }
],
v6 = {
  "alias": null,
  "args": null,
  "kind": "ScalarField",
  "name": "id",
  "storageKey": null
},
v7 = {
  "alias": null,
  "args": [
    {
      "kind": "Variable",
      "name": "planId",
      "variableName": "planId"
    }
  ],
  "concreteType": "PlanWithHistory",
  "kind": "LinkedField",
  "name": "plan",
  "plural": false,
  "selections": [
    (v6/*:: as any*/),
    {
      "alias": null,
      "args": [
        {
          "kind": "Variable",
          "name": "baseId",
          "variableName": "baseId"
        },
        {
          "kind": "Variable",
          "name": "baseTimestamp",
          "variableName": "baseTimestamp"
        },
        {
          "kind": "Variable",
          "name": "ianaTimezoneName",
          "variableName": "ianaTimezoneName"
        }
      ],
      "concreteType": "PlanParamsChangePatched",
      "kind": "LinkedField",
      "name": "planParamsPreBase",
      "plural": true,
      "selections": [
        (v6/*:: as any*/),
        {
          "alias": null,
          "args": null,
          "kind": "ScalarField",
          "name": "params",
          "storageKey": null
        }
      ],
      "storageKey": null
    }
  ],
  "storageKey": null
};
return {
  "fragment": {
    "argumentDefinitions": [
      (v0/*:: as any*/),
      (v1/*:: as any*/),
      (v2/*:: as any*/),
      (v3/*:: as any*/),
      (v4/*:: as any*/)
    ],
    "kind": "Fragment",
    "metadata": null,
    "name": "UseServerHistoryFromStartQuery",
    "selections": [
      {
        "alias": null,
        "args": (v5/*:: as any*/),
        "concreteType": "User",
        "kind": "LinkedField",
        "name": "user",
        "plural": false,
        "selections": [
          (v7/*:: as any*/)
        ],
        "storageKey": null
      }
    ],
    "type": "Query",
    "abstractKey": null
  },
  "kind": "Request",
  "operation": {
    "argumentDefinitions": [
      (v4/*:: as any*/),
      (v3/*:: as any*/),
      (v1/*:: as any*/),
      (v0/*:: as any*/),
      (v2/*:: as any*/)
    ],
    "kind": "Operation",
    "name": "UseServerHistoryFromStartQuery",
    "selections": [
      {
        "alias": null,
        "args": (v5/*:: as any*/),
        "concreteType": "User",
        "kind": "LinkedField",
        "name": "user",
        "plural": false,
        "selections": [
          (v7/*:: as any*/),
          (v6/*:: as any*/)
        ],
        "storageKey": null
      }
    ]
  },
  "params": {
    "cacheID": "8eefa90346d9508960428f688998e37c",
    "id": null,
    "metadata": {},
    "name": "UseServerHistoryFromStartQuery",
    "operationKind": "query",
    "text": "query UseServerHistoryFromStartQuery(\n  $userId: ID!\n  $planId: String!\n  $baseTimestamp: Float!\n  $baseId: String!\n  $ianaTimezoneName: String!\n) {\n  user(userId: $userId) {\n    plan(planId: $planId) {\n      id\n      planParamsPreBase(baseTimestamp: $baseTimestamp, baseId: $baseId, ianaTimezoneName: $ianaTimezoneName) {\n        id\n        params\n      }\n    }\n    id\n  }\n}\n"
  }
};
})();

(node as any).hash = "fddd77ee82c719fbc24ffaf4492568b8";

export default node;
