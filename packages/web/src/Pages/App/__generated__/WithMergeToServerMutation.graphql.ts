/**
 * @generated SignedSource<<70b841e76414c0305888fb321ef79e27>>
 * @lightSyntaxTransform
 */

/* tslint:disable */
/* eslint-disable */
// @ts-nocheck

import { ConcreteRequest } from 'relay-runtime';
import { FragmentRefs } from "relay-runtime";
export type UserMergeFromClientInput = {
  guestPlan?: UserPlanCreatePlanInput | null | undefined;
  linkPlan?: UserMergeFromClientLinkPlanInput | null | undefined;
  nonPlanParams?: string | null | undefined;
  userId: string;
};
export type UserPlanCreatePlanInput = {
  planParamsHistory: ReadonlyArray<UserPlanCreatePlanParamsHistryInput>;
  reverseHeadIndex: number;
};
export type UserPlanCreatePlanParamsHistryInput = {
  change: string;
  id: string;
  params: string;
};
export type UserMergeFromClientLinkPlanInput = {
  label: string;
  plan: UserPlanCreatePlanInput;
};
export type WithMergeToServerMutation$variables = {
  input: UserMergeFromClientInput;
};
export type WithMergeToServerMutation$data = {
  readonly userMergeFromClient: {
    readonly guestPlan: {
      readonly label: string | null | undefined;
      readonly " $fragmentSpreads": FragmentRefs<"PlanWithoutParamsFragment">;
    } | null | undefined;
    readonly linkPlan: {
      readonly label: string | null | undefined;
      readonly " $fragmentSpreads": FragmentRefs<"PlanWithoutParamsFragment">;
    } | null | undefined;
  };
};
export type WithMergeToServerMutation = {
  response: WithMergeToServerMutation$data;
  variables: WithMergeToServerMutation$variables;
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
    "kind": "Variable",
    "name": "input",
    "variableName": "input"
  }
],
v2 = {
  "alias": null,
  "args": null,
  "kind": "ScalarField",
  "name": "label",
  "storageKey": null
},
v3 = [
  (v2/*:: as any*/),
  {
    "args": null,
    "kind": "FragmentSpread",
    "name": "PlanWithoutParamsFragment"
  }
],
v4 = [
  (v2/*:: as any*/),
  {
    "alias": null,
    "args": null,
    "kind": "ScalarField",
    "name": "id",
    "storageKey": null
  },
  {
    "alias": null,
    "args": null,
    "kind": "ScalarField",
    "name": "isMain",
    "storageKey": null
  },
  {
    "alias": null,
    "args": null,
    "kind": "ScalarField",
    "name": "slug",
    "storageKey": null
  },
  {
    "alias": null,
    "args": null,
    "kind": "ScalarField",
    "name": "addedToServerAt",
    "storageKey": null
  },
  {
    "alias": null,
    "args": null,
    "kind": "ScalarField",
    "name": "sortTime",
    "storageKey": null
  },
  {
    "alias": null,
    "args": null,
    "kind": "ScalarField",
    "name": "lastSyncAt",
    "storageKey": null
  }
];
return {
  "fragment": {
    "argumentDefinitions": (v0/*:: as any*/),
    "kind": "Fragment",
    "metadata": null,
    "name": "WithMergeToServerMutation",
    "selections": [
      {
        "alias": null,
        "args": (v1/*:: as any*/),
        "concreteType": "UserMergeFromClientResult",
        "kind": "LinkedField",
        "name": "userMergeFromClient",
        "plural": false,
        "selections": [
          {
            "alias": null,
            "args": null,
            "concreteType": "PlanWithHistory",
            "kind": "LinkedField",
            "name": "guestPlan",
            "plural": false,
            "selections": (v3/*:: as any*/),
            "storageKey": null
          },
          {
            "alias": null,
            "args": null,
            "concreteType": "PlanWithHistory",
            "kind": "LinkedField",
            "name": "linkPlan",
            "plural": false,
            "selections": (v3/*:: as any*/),
            "storageKey": null
          }
        ],
        "storageKey": null
      }
    ],
    "type": "Mutation",
    "abstractKey": null
  },
  "kind": "Request",
  "operation": {
    "argumentDefinitions": (v0/*:: as any*/),
    "kind": "Operation",
    "name": "WithMergeToServerMutation",
    "selections": [
      {
        "alias": null,
        "args": (v1/*:: as any*/),
        "concreteType": "UserMergeFromClientResult",
        "kind": "LinkedField",
        "name": "userMergeFromClient",
        "plural": false,
        "selections": [
          {
            "alias": null,
            "args": null,
            "concreteType": "PlanWithHistory",
            "kind": "LinkedField",
            "name": "guestPlan",
            "plural": false,
            "selections": (v4/*:: as any*/),
            "storageKey": null
          },
          {
            "alias": null,
            "args": null,
            "concreteType": "PlanWithHistory",
            "kind": "LinkedField",
            "name": "linkPlan",
            "plural": false,
            "selections": (v4/*:: as any*/),
            "storageKey": null
          }
        ],
        "storageKey": null
      }
    ]
  },
  "params": {
    "cacheID": "309e001aa79c830f20f5910000646058",
    "id": null,
    "metadata": {},
    "name": "WithMergeToServerMutation",
    "operationKind": "mutation",
    "text": "mutation WithMergeToServerMutation(\n  $input: UserMergeFromClientInput!\n) {\n  userMergeFromClient(input: $input) {\n    guestPlan {\n      label\n      ...PlanWithoutParamsFragment\n      id\n    }\n    linkPlan {\n      label\n      ...PlanWithoutParamsFragment\n      id\n    }\n  }\n}\n\nfragment PlanWithoutParamsFragment on PlanWithHistory {\n  id\n  isMain\n  label\n  slug\n  addedToServerAt\n  sortTime\n  lastSyncAt\n}\n"
  }
};
})();

(node as any).hash = "8efefa29cbb8eeece5050a8bd2143b15";

export default node;
