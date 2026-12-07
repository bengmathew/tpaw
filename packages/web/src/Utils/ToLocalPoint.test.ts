import { toLocalPoint } from './ToLocalPoint'

describe('toLocalPoint', () => {
  test('uses element-relative coordinates for HTML elements', () => {
    const canvas = document.createElement('canvas')
    Object.defineProperties(canvas, {
      clientLeft: { value: 2 },
      clientTop: { value: 3 },
    })
    canvas.getBoundingClientRect = () => ({ left: 10, top: 20 }) as DOMRect

    expect(toLocalPoint(canvas, { clientX: 22, clientY: 38 })).toEqual({
      x: 10,
      y: 15,
    })
  })

  test('normalizes touch coordinates', () => {
    const canvas = document.createElement('canvas')
    canvas.getBoundingClientRect = () => ({ left: 10, top: 20 }) as DOMRect

    expect(
      toLocalPoint(canvas, {
        changedTouches: [{ clientX: 22, clientY: 38 }],
      }),
    ).toEqual({ x: 12, y: 18 })
  })

  test('returns null when the touch event has no changed touches', () => {
    const canvas = document.createElement('canvas')
    expect(toLocalPoint(canvas, { changedTouches: [] })).toBeNull()
  })

  test('transforms viewport coordinates into the SVG view box', () => {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
    const inverseMatrix = {} as DOMMatrix
    const screenCTM = {
      inverse: jest.fn(() => inverseMatrix),
    } as unknown as DOMMatrix
    const svgPoint = {
      x: 0,
      y: 0,
      matrixTransform: jest.fn(() => ({ x: 25, y: 60 }) as DOMPoint),
    } as unknown as DOMPoint
    Object.defineProperties(svg, {
      createSVGPoint: { value: () => svgPoint },
      getScreenCTM: { value: () => screenCTM },
    })

    expect(toLocalPoint(svg, { clientX: 125, clientY: 10 })).toEqual({
      x: 25,
      y: 60,
    })
    expect(svgPoint.x).toBe(125)
    expect(svgPoint.y).toBe(10)
    expect(svgPoint.matrixTransform).toHaveBeenCalledWith(inverseMatrix)
  })
})
