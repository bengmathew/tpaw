module.exports = {
  // ...
  src: "./src",
  language: "typescript", // "javascript" | "typescript" | "flow"
  schema: "../server/generated/schema.graphql",
  excludes: ["**/node_modules/**", "**/__mocks__/**", "**/__generated__/**"],
  noFutureProofEnums:true
}
