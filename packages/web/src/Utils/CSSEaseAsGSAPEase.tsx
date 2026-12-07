import gsap from 'gsap'
import CustomEase from 'gsap/dist/CustomEase'
gsap.registerPlugin(CustomEase)

export const cssEaseAsGSAPEase = CustomEase.create(
  'cssEase',
  '0.25,0.1,0.25,1.0'
)
