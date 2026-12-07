import { lineFromPoints } from './LineFromPoints'

test('closes an SVG path containing a single point', () => {
  expect(lineFromPoints([[-1, 2]])).toBe('M-1,2Z')
})

test('draws an open SVG path through each point in order', () => {
  expect(
    lineFromPoints([
      [0, 0],
      [5.25, -2],
      [1, 3],
    ]),
  ).toBe('M0,0L5.25,-2L1,3')
})
