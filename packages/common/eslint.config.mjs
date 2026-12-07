import tsPlugin from '@typescript-eslint/eslint-plugin'
import promise from 'eslint-plugin-promise'
import { defineConfig, globalIgnores } from 'eslint/config'
import globals from 'globals'

export default defineConfig(
  globalIgnores(['dist/', 'generated/']),
  {
    files: ['src/**/*.ts'],
    linterOptions: { reportUnusedDisableDirectives: 'off' },
    extends: [
      tsPlugin.configs['flat/recommended-type-checked'],
      promise.configs['flat/recommended'],
    ],
    languageOptions: {
      ecmaVersion: 2018,
      sourceType: 'module',
      globals: globals.node,
      parserOptions: {
        project: './tsconfig.json',
        tsconfigRootDir: import.meta.dirname,
      },
    },
    rules: {
      '@typescript-eslint/no-floating-promises': 'error',
      '@typescript-eslint/no-empty-function': 'off',
      '@typescript-eslint/no-namespace': 'off',
      '@typescript-eslint/require-await': 'off',
      '@typescript-eslint/no-unused-vars': 'off',
    },
  },
)
