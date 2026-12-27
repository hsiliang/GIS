import Foundation
import Vision
import ImageIO
// usage: ocr image.png  -> one JSON line per text: text, confidence, x, y, w, h in pixels (y down)
let path = CommandLine.arguments[1]
guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
      let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { exit(2) }
let W = Double(img.width), H = Double(img.height)
let req = VNRecognizeTextRequest()
req.recognitionLevel = .accurate
req.usesLanguageCorrection = false
req.recognitionLanguages = ["zh-Hant", "en-US"]
req.minimumTextHeight = 0.008
try VNImageRequestHandler(cgImage: img, options: [:]).perform([req])
for o in req.results ?? [] {
    guard let c = o.topCandidates(1).first else { continue }
    let b = o.boundingBox
    let row: [String: Any] = ["text": c.string, "confidence": c.confidence, "x": b.minX * W, "y": (1 - b.maxY) * H,
                              "w": b.width * W, "h": b.height * H]
    print(String(data: try JSONSerialization.data(withJSONObject: row), encoding: .utf8)!)
}
