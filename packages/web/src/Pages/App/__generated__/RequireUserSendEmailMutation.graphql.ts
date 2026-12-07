/**
 * @generated SignedSource<<492c6cd2879efe27e7fbd85fec121026>>
 * @lightSyntaxTransform
 */

/* tslint:disable */
/* eslint-disable */
// @ts-nocheck

import { ConcreteRequest } from 'relay-runtime';
export type SendSignInEmailInput = {
  dest: string;
  email: string;
};
export type RequireUserSendEmailMutation$variables = {
  input: SendSignInEmailInput;
};
export type RequireUserSendEmailMutation$data = {
  readonly sendSignInEmail: {
    readonly __typename: "Success";
    readonly _: number;
  };
};
export type RequireUserSendEmailMutation = {
  response: RequireUserSendEmailMutation$data;
  variables: RequireUserSendEmailMutation$variables;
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
    "concreteType": "Success",
    "kind": "LinkedField",
    "name": "sendSignInEmail",
    "plural": false,
    "selections": [
      {
        "alias": null,
        "args": null,
        "kind": "ScalarField",
        "name": "__typename",
        "storageKey": null
      },
      {
        "alias": null,
        "args": null,
        "kind": "ScalarField",
        "name": "_",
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
    "name": "RequireUserSendEmailMutation",
    "selections": (v1/*:: as any*/),
    "type": "Mutation",
    "abstractKey": null
  },
  "kind": "Request",
  "operation": {
    "argumentDefinitions": (v0/*:: as any*/),
    "kind": "Operation",
    "name": "RequireUserSendEmailMutation",
    "selections": (v1/*:: as any*/)
  },
  "params": {
    "cacheID": "d7a19ea887244d759de1f412dd6b9bc2",
    "id": null,
    "metadata": {},
    "name": "RequireUserSendEmailMutation",
    "operationKind": "mutation",
    "text": "mutation RequireUserSendEmailMutation(\n  $input: SendSignInEmailInput!\n) {\n  sendSignInEmail(input: $input) {\n    __typename\n    _\n  }\n}\n"
  }
};
})();

(node as any).hash = "91d02cd1c4e3ead004befc21dd035406";

export default node;
