import type { XY } from './Geometry'

type ClientPoint = Pick<PointerEvent, 'clientX' | 'clientY'>
type LocalPointEvent = ClientPoint | { changedTouches: ArrayLike<ClientPoint> }

export const toLocalPoint = (
  element: HTMLElement | SVGSVGElement,
  event: LocalPointEvent,
): XY | null => {
  const clientPoint =
    'changedTouches' in event ? event.changedTouches[0] : event

  if (!clientPoint) return null

  const { clientX, clientY } = clientPoint
  if ('createSVGPoint' in element) {
    const screenCTM = element.getScreenCTM()
    if (!screenCTM) return null

    const point = element.createSVGPoint()
    point.x = clientX
    point.y = clientY
    const transformed = point.matrixTransform(screenCTM.inverse())
    return { x: transformed.x, y: transformed.y }
  }

  const rect = element.getBoundingClientRect()
  return {
    x: clientX - rect.left - element.clientLeft,
    y: clientY - rect.top - element.clientTop,
  }
}
