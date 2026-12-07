import { fGet } from '../Utils'

export const lineFromPoints = (points: [number, number][]) => {
  const [x, y] = fGet(points[0])
  const path = `M${x},${y}${points
    .slice(1)
    .map(([x, y]) => `L${x},${y}`)
    .join('')}`
  return points.length === 1 ? `${path}Z` : path
}
