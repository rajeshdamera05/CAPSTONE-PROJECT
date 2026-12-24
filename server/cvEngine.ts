import sharp from 'sharp';
import type { CVAnalysisResult, GradeLabel } from '../src/types/areca.ts';

/**
 * Compute 64-bit perceptual difference hash (dHash) via 9x8 grayscale resize.
 * Used to catch near-duplicate images across dataset splits and avoid leakage.
 */
export async function computeImageDHash(buffer: Buffer): Promise<{
  dhash: string;
  width: number;
  height: number;
}> {
  const image = sharp(buffer, { failOn: 'error' });
  const metadata = await image.metadata();
  const width = metadata.width ?? 0;
  const height = metadata.height ?? 0;

  if (width < 32 || height < 32) {
    throw new Error(`Image dimensions too small (${width}x${height}px)`);
  }

  const { data } = await image
    .clone()
    .grayscale()
    .resize(9, 8, { fit: 'fill' })
    .raw()
    .toBuffer({ resolveWithObject: true });

  let bitString = '';
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const left = data[y * 9 + x];
      const right = data[y * 9 + x + 1];
      bitString += left > right ? '1' : '0';
    }
  }

  const hex = BigInt('0b' + bitString).toString(16).padStart(16, '0');
  return { dhash: hex, width, height };
}

/**
 * Create a compact JPEG thumbnail data URL for analysis history previews.
 */
export async function createThumbnailDataUrl(buffer: Buffer): Promise<string> {
  const thumbBuffer = await sharp(buffer)
    .rotate()
    .resize(280, 280, { fit: 'inside', withoutEnlargement: true })
    .jpeg({ quality: 82 })
    .toBuffer();
  return `data:image/jpeg;base64,${thumbBuffer.toString('base64')}`;
}

function rgbToHsv(r: number, g: number, b: number): [number, number, number] {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const diff = max - min;

  let h = 0;
  if (diff !== 0) {
    if (max === rn) {
      h = 60 * (((gn - bn) / diff) % 6);
    } else if (max === gn) {
      h = 60 * ((bn - rn) / diff + 2);
    } else {
      h = 60 * ((rn - gn) / diff + 4);
    }
  }
  if (h < 0) h += 360;

  const s = max === 0 ? 0 : diff / max;
  const v = max;
  return [h, s, v];
}

/**
 * Deterministic pixel-level Computer Vision pre-screening & physical analyzer.
 * Runs real Laplacian sharpness, brightness/contrast, foreground segmentation,
 * HSV color ratios, surface spot/bruising coverage, Sobel crack edge density,
 * and circularity measurements directly on uploaded image pixels.
 */
export async function analyzeArecanutPixels(buffer: Buffer): Promise<CVAnalysisResult> {
  try {
    const base = sharp(buffer, { failOn: 'error' }).rotate();
    const meta = await base.metadata();
    const origW = meta.width ?? 0;
    const origH = meta.height ?? 0;

    if (origW < 32 || origH < 32) {
      return {
        readable: false,
        dimensions: { width: origW, height: origH },
        suitableForAnalysis: false,
        containsArecanut: false,
        suitabilityMetrics: {
          blurLaplacianVariance: 0,
          blurPassed: false,
          meanBrightness: 0,
          brightnessPassed: false,
          contrastStd: 0,
          resolutionPassed: false,
        },
        physicalMetrics: {
          foregroundCoveragePct: 0,
          circularity: 0,
          aspectRatio: 1,
          healthyBrownSurfacePct: 0,
          darkSpotsBruisingPct: 0,
          paleDiscolorationPct: 0,
          moldHuePct: 0,
          surfaceCrackDensityPct: 0,
        },
        observations: ['Image resolution is below minimum 32x32px threshold.'],
        error: 'Image resolution too small to inspect.',
      };
    }

    // Resize working analysis buffer to 224x224 (consistent with MobileNetV2 input geometry)
    const size = 224;
    const { data: rgb } = await base
      .clone()
      .resize(size, size, { fit: 'fill' })
      .removeAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });

    const totalPixels = size * size;
    const gray = new Float64Array(totalPixels);

    let sumGray = 0;
    for (let i = 0; i < totalPixels; i++) {
      const r = rgb[i * 3];
      const g = rgb[i * 3 + 1];
      const b = rgb[i * 3 + 2];
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[i] = lum;
      sumGray += lum;
    }
    const meanBrightness = sumGray / totalPixels;

    let sumSqDiff = 0;
    for (let i = 0; i < totalPixels; i++) {
      const d = gray[i] - meanBrightness;
      sumSqDiff += d * d;
    }
    const contrastStd = Math.sqrt(sumSqDiff / totalPixels);

    // 3x3 discrete Laplacian variance for blur detection
    let lapSum = 0;
    let lapSqSum = 0;
    let lapCount = 0;
    for (let y = 1; y < size - 1; y++) {
      for (let x = 1; x < size - 1; x++) {
        const idx = y * size + x;
        const lap =
          gray[idx - size] +
          gray[idx + size] +
          gray[idx - 1] +
          gray[idx + 1] -
          4 * gray[idx];
        lapSum += lap;
        lapSqSum += lap * lap;
        lapCount++;
      }
    }
    const lapMean = lapSum / lapCount;
    const laplacianVar = lapSqSum / lapCount - lapMean * lapMean;

    const blurPassed = laplacianVar >= 35;
    const brightnessPassed = meanBrightness >= 35 && meanBrightness <= 228;
    const resolutionPassed = origW >= 128 && origH >= 128;
    const suitableForAnalysis = blurPassed && brightnessPassed && resolutionPassed;

    // Estimate background brightness from image border ring (10px margin)
    let borderSum = 0;
    let borderCount = 0;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        if (x < 10 || x >= size - 10 || y < 10 || y >= size - 10) {
          borderSum += gray[y * size + x];
          borderCount++;
        }
      }
    }
    const borderMean = borderSum / Math.max(1, borderCount);
    const brightBg = borderMean > 135;

    // Segment foreground pixels and extract HSV + shape features
    const fgMask = new Uint8Array(totalPixels);
    let fgPixels = 0;
    let brownPixels = 0;
    let darkSpotPixels = 0;
    let palePixels = 0;
    let moldHuePixels = 0;

    let minX = size;
    let maxX = 0;
    let minY = size;
    let maxY = 0;

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const i = y * size + x;
        const r = rgb[i * 3];
        const g = rgb[i * 3 + 1];
        const b = rgb[i * 3 + 2];
        const [h, s, v] = rgbToHsv(r, g, b);
        const lum = gray[i];

        // Foreground check: chroma present OR distinct contrast against border background
        const isForeground =
          s > 0.14 ||
          (brightBg ? lum < borderMean - 22 : lum > borderMean + 22);

        if (isForeground) {
          fgMask[i] = 1;
          fgPixels++;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;

          // Healthy dried/ripe arecanut brown, russet, ochre, amber hues (~6° to 52°)
          if (h >= 6 && h <= 55 && s >= 0.14 && v >= 0.16) {
            brownPixels++;
          }
          // Dark spots, bruising, necrotic patches
          if (v < 0.22) {
            darkSpotPixels++;
          }
          // Pale/bleached areas inside foreground
          if (s < 0.18 && v > 0.58) {
            palePixels++;
          }
          // Greenish/olive fungal mold discoloration
          if (h >= 70 && h <= 165 && s >= 0.15) {
            moldHuePixels++;
          }
        }
      }
    }

    const fgRatio = fgPixels / totalPixels;
    const brownRatio = fgPixels > 50 ? brownPixels / fgPixels : 0;
    const darkSpotRatio = fgPixels > 50 ? darkSpotPixels / fgPixels : 0;
    const paleRatio = fgPixels > 50 ? palePixels / fgPixels : 0;
    const moldRatio = fgPixels > 50 ? moldHuePixels / fgPixels : 0;

    // Approximate perimeter & circularity from foreground mask
    let perimeter = 0;
    let crackEdges = 0;
    for (let y = 1; y < size - 1; y++) {
      for (let x = 1; x < size - 1; x++) {
        const idx = y * size + x;
        if (fgMask[idx] === 1) {
          if (
            fgMask[idx - 1] === 0 ||
            fgMask[idx + 1] === 0 ||
            fgMask[idx - size] === 0 ||
            fgMask[idx + size] === 0
          ) {
            perimeter++;
          }
          // Sobel gradient magnitude for surface cracks/ridges
          const gx =
            -gray[idx - size - 1] +
            gray[idx - size + 1] -
            2 * gray[idx - 1] +
            2 * gray[idx + 1] -
            gray[idx + size - 1] +
            gray[idx + size + 1];
          const gy =
            -gray[idx - size - 1] -
            2 * gray[idx - size] -
            gray[idx - size + 1] +
            gray[idx + size - 1] +
            2 * gray[idx + size] +
            gray[idx + size + 1];
          const mag = Math.sqrt(gx * gx + gy * gy);
          if (mag > 110) {
            crackEdges++;
          }
        }
      }
    }

    const circularity =
      perimeter > 0 ? Math.min(1, (4 * Math.PI * fgPixels) / (perimeter * perimeter)) : 0;
    const bw = Math.max(1, maxX - minX + 1);
    const bh = Math.max(1, maxY - minY + 1);
    const aspectRatio = fgPixels > 50 ? bw / bh : 1;
    const crackEdgeRatio = fgPixels > 50 ? crackEdges / fgPixels : 0;

    const containsArecanut =
      fgRatio >= 0.05 &&
      fgRatio <= 0.95 &&
      (brownRatio >= 0.16 || darkSpotRatio >= 0.24);

    const observations: string[] = [];
    if (!resolutionPassed) {
      observations.push(
        `Low image resolution (${origW}x${origH}px). Capture at least 224x224px for inspection.`
      );
    }
    if (!blurPassed) {
      observations.push(
        `Image sharpness is below threshold (Laplacian variance ${laplacianVar.toFixed(1)} < 35.0); fine surface defects may be obscured.`
      );
    }
    if (!brightnessPassed) {
      observations.push(
        `Exposure outside optimal range (mean brightness ${meanBrightness.toFixed(1)}/255).`
      );
    }

    if (containsArecanut) {
      observations.push(
        `Arecanut specimen candidate occupies ${(fgRatio * 100).toFixed(1)}% of frame with silhouette circularity ${circularity.toFixed(2)} and aspect ratio ${aspectRatio.toFixed(2)}.`
      );
      observations.push(
        `Natural brown/ochre/russet coloration covers ${(brownRatio * 100).toFixed(1)}% of segmented surface.`
      );
      if (darkSpotRatio > 0.18) {
        observations.push(
          `Dark spots, deep shadows, or bruising detected across ${(darkSpotRatio * 100).toFixed(1)}% of foreground surface.`
        );
      } else {
        observations.push(
          `Minimal dark spotting observed (${(darkSpotRatio * 100).toFixed(1)}% dark pixel ratio).`
        );
      }
      if (paleRatio > 0.20) {
        observations.push(
          `Pale or sun-bleached surface regions detected (${(paleRatio * 100).toFixed(1)}%).`
        );
      }
      if (moldRatio > 0.08) {
        observations.push(
          `Possible greenish/olive mold discoloration detected (${(moldRatio * 100).toFixed(1)}% of surface).`
        );
      }
      if (crackEdgeRatio > 0.14) {
        observations.push(
          `Elevated surface crack/texture gradient density (${(crackEdgeRatio * 100).toFixed(1)}%).`
        );
      }
    } else {
      observations.push(
        'No distinct arecanut specimen detected in the foreground color and shape profile.'
      );
    }

    let provisionalSurfaceTier: GradeLabel | null = null;
    let provisionalSurfaceSummary =
      'No arecanut surface profile detected or image failed suitability checks.';

    if (containsArecanut && suitableForAnalysis) {
      if (moldRatio >= 0.08 || darkSpotRatio >= 0.38 || crackEdgeRatio >= 0.24) {
        provisionalSurfaceTier = 'Rejected';
        provisionalSurfaceSummary =
          'CV Surface Profile: Severe dark spotting, mold discoloration, or surface cracking detected (resembles Rejected criteria — requires trained model/manual confirmation).';
      } else if (darkSpotRatio >= 0.22 || paleRatio >= 0.28 || crackEdgeRatio >= 0.16) {
        provisionalSurfaceTier = 'Grade C';
        provisionalSurfaceSummary =
          'CV Surface Profile: Noticeable surface spots, pale discoloration, or cracks observed (resembles Grade C criteria — requires trained model/manual confirmation).';
      } else if (darkSpotRatio >= 0.10 || paleRatio >= 0.14 || brownRatio < 0.55) {
        provisionalSurfaceTier = 'Grade B';
        provisionalSurfaceSummary =
          'CV Surface Profile: Moderate surface imperfections or uneven coloration detected (resembles Grade B criteria — requires trained model/manual confirmation).';
      } else {
        provisionalSurfaceTier = 'Grade A';
        provisionalSurfaceSummary =
          'CV Surface Profile: Uniform brown/russet surface with minimal visible spotting or cracks (resembles Grade A criteria — requires trained model/manual confirmation).';
      }
    }

    observations.push(
      'Inspection scope: External photograph analysis only. Internal kernel rot, hollow core, or moisture content cannot be verified without physical cutting or spectroscopy.'
    );

    return {
      readable: true,
      dimensions: { width: origW, height: origH },
      suitableForAnalysis,
      containsArecanut,
      suitabilityMetrics: {
        blurLaplacianVariance: Number(laplacianVar.toFixed(2)),
        blurPassed,
        meanBrightness: Number(meanBrightness.toFixed(2)),
        brightnessPassed,
        contrastStd: Number(contrastStd.toFixed(2)),
        resolutionPassed,
      },
      physicalMetrics: {
        foregroundCoveragePct: Number((fgRatio * 100).toFixed(1)),
        circularity: Number(circularity.toFixed(3)),
        aspectRatio: Number(aspectRatio.toFixed(2)),
        healthyBrownSurfacePct: Number((brownRatio * 100).toFixed(1)),
        darkSpotsBruisingPct: Number((darkSpotRatio * 100).toFixed(1)),
        paleDiscolorationPct: Number((paleRatio * 100).toFixed(1)),
        moldHuePct: Number((moldRatio * 100).toFixed(1)),
        surfaceCrackDensityPct: Number((crackEdgeRatio * 100).toFixed(1)),
      },
      provisionalSurfaceTier,
      provisionalSurfaceSummary,
      observations,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Unable to decode image file.';
    return {
      readable: false,
      dimensions: { width: 0, height: 0 },
      suitableForAnalysis: false,
      containsArecanut: false,
      suitabilityMetrics: {
        blurLaplacianVariance: 0,
        blurPassed: false,
        meanBrightness: 0,
        brightnessPassed: false,
        contrastStd: 0,
        resolutionPassed: false,
      },
      physicalMetrics: {
        foregroundCoveragePct: 0,
        circularity: 0,
        aspectRatio: 1,
        healthyBrownSurfacePct: 0,
        darkSpotsBruisingPct: 0,
        paleDiscolorationPct: 0,
        moldHuePct: 0,
        surfaceCrackDensityPct: 0,
      },
      observations: [`Corrupted or unsupported image: ${message}`],
      error: message,
    };
  }
}
