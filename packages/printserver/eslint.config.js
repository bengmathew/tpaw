import tsPlugin from '@typescript-eslint/eslint-plugin'
import tsParser from '@typescript-eslint/parser'
import { defineConfig, globalIgnores } from 'eslint/config'
import promise from 'eslint-plugin-promise'
import globals from 'globals'

export default defineConfig([
  globalIgnores(['generated/**']),
  {
    files: ['**/*.ts'],
    extends: [
      tsPlugin.configs['flat/recommended-type-checked'],
      promise.configs['flat/recommended'],
    ],
    languageOptions: {
      parser: tsParser,
      parserOptions: {
        project: './tsconfig.json',
        tsconfigRootDir: import.meta.dirname,
      },
      globals: globals.node,
    },
    rules: {
      '@typescript-eslint/no-floating-promises': 'error',
      '@typescript-eslint/no-empty-function': 'off',
      '@typescript-eslint/no-namespace': 'off',
      '@typescript-eslint/require-await': 'off',
      '@typescript-eslint/no-unused-vars': 'warn',
    },
  },
])
