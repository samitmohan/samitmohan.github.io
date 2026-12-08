// Cut each named Things photo out of its background with Apple Vision.
// Writes <name>.png (every instance) and <name>-<i>.png (one instance each) into the output folder.
//   swift scripts/pile/cut.swift public/things /tmp/pile-cut espresso-57 uno ...
import CoreImage
import Foundation
import Vision

let dir = CommandLine.arguments[1], out = CommandLine.arguments[2]
let write = { (buf: CVPixelBuffer, name: String) in
  try CIContext().writePNGRepresentation(
    of: CIImage(cvPixelBuffer: buf), to: URL(fileURLWithPath: "\(out)/\(name).png"),
    format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
}
for f in CommandLine.arguments.dropFirst(3) {
  let handler = VNImageRequestHandler(url: URL(fileURLWithPath: "\(dir)/\(f).webp"))
  let req = VNGenerateForegroundInstanceMaskRequest()
  try handler.perform([req])
  guard let obs = req.results?.first else { fatalError("\(f): no subject found") }
  try write(obs.generateMaskedImage(ofInstances: obs.allInstances, from: handler, croppedToInstancesExtent: true), f)
  for i in obs.allInstances {
    try write(obs.generateMaskedImage(ofInstances: [i], from: handler, croppedToInstancesExtent: true), "\(f)-\(i)")
  }
}
