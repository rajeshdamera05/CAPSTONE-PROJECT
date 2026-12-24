import { useRef, useState, type ChangeEvent } from 'react';
import {
  AlertTriangle,
  Archive,
  Cpu,
  ImagePlus,
  Loader2,
  RotateCcw,
  Tag,
} from 'lucide-react';
import {
  apiRelabelImage,
  apiResetDataset,
  apiTrainModel,
  apiUploadImages,
  apiUploadZip,
} from '../lib/clientService';
import type {
  DatasetAuditReport,
  DatasetCategory,
  MLBackendStatus,
} from '../types/areca';
import { ALL_GRADES } from '../types/areca';

interface DatasetViewProps {
  audit: DatasetAuditReport;
  onDatasetUpdated: (next: DatasetAuditReport) => void;
  onMLStatusUpdated: (next: MLBackendStatus) => void;
}

const CATEGORIES: DatasetCategory[] = [...ALL_GRADES, 'Unlabelled'];

export function DatasetView({ audit, onDatasetUpdated, onMLStatusUpdated }: DatasetViewProps) {
  const zipInputRef = useRef<HTMLInputElement | null>(null);
  const imgInputRef = useRef<HTMLInputElement | null>(null);

  const [uploadingZip, setUploadingZip] = useState(false);
  const [uploadingImgs, setUploadingImgs] = useState(false);
  const [training, setTraining] = useState(false);
  const [targetLabel, setTargetLabel] = useState<DatasetCategory>('Grade A');
  const [filterCat, setFilterCat] = useState<DatasetCategory | 'All'>('All');
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleZipUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 30 * 1024 * 1024) {
      setError(
        `ZIP archive is ${(file.size / (1024 * 1024)).toFixed(1)} MB, which exceeds the 30 MB browser upload limit. Split into smaller archives or upload images directly in batches.`
      );
      if (zipInputRef.current) zipInputRef.current.value = '';
      return;
    }
    setUploadingZip(true);
    setError(null);
    setStatusMessage(null);
    try {
      const data = await apiUploadZip(file);
      onDatasetUpdated(data);
      setStatusMessage(
        `Inspected ${data.totalFilesScanned} file(s): ${data.validUniqueLabelled} unique labelled, ${data.unlabelledCount} unlabelled, ${data.duplicateCount} duplicate(s), ${data.corruptedCount} corrupted.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'ZIP upload failed.');
    } finally {
      setUploadingZip(false);
      if (zipInputRef.current) zipInputRef.current.value = '';
    }
  };

  const handleAddImages = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setUploadingImgs(true);
    setError(null);
    setStatusMessage(null);
    try {
      const data = await apiUploadImages(Array.from(files), targetLabel);
      onDatasetUpdated(data.audit);
      setStatusMessage(
        `Added ${data.addedCount} unique image(s) to ${targetLabel}. Skipped ${data.skippedDuplicates.length} duplicate(s) and ${data.skippedCorrupted.length} corrupted file(s).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Image upload failed.');
    } finally {
      setUploadingImgs(false);
      if (imgInputRef.current) imgInputRef.current.value = '';
    }
  };

  const handleRelabel = async (imageId: string, newLabel: DatasetCategory) => {
    setError(null);
    try {
      const data = await apiRelabelImage(imageId, newLabel);
      onDatasetUpdated(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to update label.');
    }
  };

  const handleReset = async () => {
    setError(null);
    setStatusMessage(null);
    try {
      const data = await apiResetDataset();
      onDatasetUpdated(data);
      setStatusMessage('Dataset reset to initial declared baseline.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reset dataset.');
    }
  };

  const handleTrainModel = async () => {
    setTraining(true);
    setError(null);
    setStatusMessage(null);
    try {
      const data = await apiTrainModel();
      onMLStatusUpdated(data);
      setStatusMessage(
        `Model trained on ${data.trainedClasses.join(', ')} (${data.isPrototypeSmallDataset ? 'Small-Dataset Prototype — collect 30–50+ per class for production' : 'Balanced'}). Untrained classes: ${data.untrainedClasses.length > 0 ? data.untrainedClasses.join(', ') : 'None'}.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Training failed.');
    } finally {
      setTraining(false);
    }
  };

  const classesReadyForPrototype = ALL_GRADES.filter(
    (g) => (audit.classCounts[g] ?? 0) >= 2
  ).length;
  const canTrainBuiltIn = audit.zipUploaded && classesReadyForPrototype >= 2;

  const filteredImages =
    filterCat === 'All'
      ? audit.images
      : audit.images.filter((img) => img.label === filterCat);

  return (
    <div className="space-y-8">
      {/* Upload Controls */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-[#DDE5DE] rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2 text-[#111C14]">
              <Archive className="w-5 h-5 text-[#14532D]" />
              <h2 className="text-lg font-semibold">Upload Dataset ZIP Archive</h2>
            </div>
            <p className="mt-2 text-xs text-[#475A4C] leading-relaxed">
              Automatically scans folder names and filenames for explicit grade labels, detects exact (SHA-256) and perceptual (dHash) duplicates, flags corrupted files, and isolates unlabelled images without inventing labels.
            </p>
          </div>

          <div className="mt-5 flex flex-wrap items-center gap-3">
            <label className="px-4 py-2.5 rounded-lg bg-[#14532D] hover:bg-[#166534] text-white text-xs sm:text-sm font-medium inline-flex items-center gap-2 cursor-pointer whitespace-nowrap">
              {uploadingZip ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Auditing ZIP...</span>
                </>
              ) : (
                <>
                  <Archive className="w-4 h-4" />
                  <span>Select .zip Dataset</span>
                </>
              )}
              <input
                ref={zipInputRef}
                type="file"
                accept=".zip,application/zip"
                onChange={handleZipUpload}
                disabled={uploadingZip}
                className="sr-only"
              />
            </label>

            {audit.zipUploaded && (
              <button
                type="button"
                onClick={handleReset}
                className="px-3.5 py-2.5 rounded-lg border border-[#CBD7CC] hover:bg-[#F2F6F2] text-xs font-medium text-[#111C14] inline-flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Reset Baseline</span>
              </button>
            )}
          </div>
        </div>

        <div className="bg-white border border-[#DDE5DE] rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2 text-[#111C14]">
              <ImagePlus className="w-5 h-5 text-[#14532D]" />
              <h2 className="text-lg font-semibold">Add Labelled Arecanut Images</h2>
            </div>
            <p className="mt-2 text-xs text-[#475A4C] leading-relaxed">
              Expand underrepresented classes (such as Grade A, Grade C, or Rejected) directly. Duplicates and unreadable files are rejected automatically.
            </p>
          </div>

          <div className="mt-5 flex flex-wrap items-center gap-3">
            <select
              value={targetLabel}
              onChange={(e) => setTargetLabel(e.target.value as DatasetCategory)}
              aria-label="Target grade label for uploaded images"
              className="px-3 py-2.5 rounded-lg border border-[#CBD7CC] bg-white text-xs sm:text-sm text-[#111C14] focus:outline-none focus:ring-2 focus:ring-[#14532D]"
            >
              {CATEGORIES.map((cat) => (
                <option key={cat} value={cat}>
                  {cat}
                </option>
              ))}
            </select>

            <label className="px-4 py-2.5 rounded-lg border border-[#14532D] text-[#14532D] hover:bg-[#EFF5EF] text-xs sm:text-sm font-medium inline-flex items-center gap-2 cursor-pointer whitespace-nowrap">
              {uploadingImgs ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Uploading...</span>
                </>
              ) : (
                <>
                  <ImagePlus className="w-4 h-4" />
                  <span>Upload Images</span>
                </>
              )}
              <input
                ref={imgInputRef}
                type="file"
                multiple
                accept="image/jpeg,image/png,image/webp,image/bmp"
                onChange={handleAddImages}
                disabled={uploadingImgs}
                className="sr-only"
              />
            </label>
          </div>
        </div>
      </section>

      {statusMessage && (
        <div className="p-4 rounded-xl bg-[#F0FDF4] border border-[#BBF7D0] text-xs sm:text-sm text-[#14532D]">
          {statusMessage}
        </div>
      )}
      {error && (
        <div className="p-4 rounded-xl bg-[#FEF2F2] border border-[#FECACA] text-xs sm:text-sm text-[#991B1B]">
          {error}
        </div>
      )}

      {/* Class Counts & Integrity Summary */}
      <section className="bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-[#111C14]">
              Class Counts, Missing Labels &amp; Integrity Checks
            </h2>
            <p className="text-xs text-[#55695A] mt-0.5">
              Minimum {audit.minSamplesPerClassRequired} unique labelled images per class recommended ({audit.recommendedSamplesPerClass}+ ideal). Prototype training activates once 2+ grades have at least 2 images each.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-xs font-mono-tabular text-[#36493B]">
              Imbalance: {audit.imbalanceRatio !== null ? `${audit.imbalanceRatio}:1` : 'N/A'} ·
              Duplicates: {audit.duplicateCount} · Corrupted: {audit.corruptedCount}
            </span>
            <button
              type="button"
              disabled={!canTrainBuiltIn || training}
              onClick={handleTrainModel}
              className="px-3.5 py-2 rounded-lg bg-[#14532D] hover:bg-[#166534] disabled:opacity-45 text-white text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
            >
              {training ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>Training...</span>
                </>
              ) : (
                <>
                  <Cpu className="w-3.5 h-3.5" />
                  <span>Train Classifier</span>
                </>
              )}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
          {ALL_GRADES.map((grade) => {
            const count = audit.classCounts[grade] ?? 0;
            const trainable = audit.trainableClasses.includes(grade);
            return (
              <div key={grade} className="p-4 rounded-lg bg-[#F6F9F6] border border-[#E6ECE6]">
                <div className="text-xs font-medium text-[#55695A]">{grade}</div>
                <div className="mt-1 text-2xl font-bold font-mono-tabular text-[#111C14]">
                  {count}
                </div>
                <div
                  className={`mt-1 text-[11px] font-semibold ${
                    trainable ? 'text-[#14532D]' : 'text-[#B45309]'
                  }`}
                >
                  {trainable ? 'Trainable' : 'NOT TRAINED'}
                </div>
              </div>
            );
          })}
          <div className="p-4 rounded-lg bg-[#FFFBEB] border border-[#FDE68A]">
            <div className="text-xs font-medium text-[#92400E]">Unlabelled</div>
            <div className="mt-1 text-2xl font-bold font-mono-tabular text-[#92400E]">
              {audit.unlabelledCount}
            </div>
            <div className="mt-1 text-[11px] font-semibold text-[#92400E]">Excluded</div>
          </div>
        </div>

        {(audit.duplicateCount > 0 || audit.corruptedCount > 0) && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2 text-xs">
            {audit.duplicateCount > 0 && (
              <div className="p-4 rounded-lg bg-[#F8FAF8] border border-[#DDE5DE]">
                <p className="font-semibold text-[#111C14]">
                  Detected Duplicates ({audit.duplicateCount})
                </p>
                <ul className="mt-2 space-y-1 text-[#475A4C] max-h-32 overflow-y-auto">
                  {audit.duplicateFiles.map((d, i) => (
                    <li key={i} className="font-mono-tabular">
                      {d.path} &rarr; matches {d.duplicateOf} ({d.type})
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {audit.corruptedCount > 0 && (
              <div className="p-4 rounded-lg bg-[#FEF2F2] border border-[#FECACA]">
                <p className="font-semibold text-[#991B1B]">
                  Corrupted / Unreadable Images ({audit.corruptedCount})
                </p>
                <ul className="mt-2 space-y-1 text-[#991B1B] max-h-32 overflow-y-auto">
                  {audit.corruptedFiles.map((c, i) => (
                    <li key={i} className="font-mono-tabular">
                      {c.path}: {c.reason}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Dataset Gallery & Manual Labelling */}
      <section className="bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-[#111C14]">Dataset Image Inspector</h2>
            <p className="text-xs text-[#55695A] mt-0.5">
              Inspect real uploaded images and manually assign labels to unlabelled files.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1 p-1 bg-[#F2F6F2] rounded-lg">
            {(['All', ...CATEGORIES] as const).map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setFilterCat(cat)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  filterCat === cat
                    ? 'bg-white text-[#111C14] shadow-xs'
                    : 'text-[#475A4C] hover:text-[#111C14]'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        {!audit.zipUploaded && audit.images.length === 0 ? (
          <div className="py-12 px-6 rounded-lg bg-[#F6F9F6] border border-dashed border-[#CBD7CC] text-center space-y-2">
            <AlertTriangle className="w-7 h-7 text-[#D97706] mx-auto" />
            <p className="text-sm font-semibold text-[#111C14]">
              Awaiting your ZIP upload to display real dataset thumbnails
            </p>
            <p className="text-xs text-[#55695A] max-w-lg mx-auto leading-relaxed">
              Per scientific integrity guidelines, synthetic images are never generated or disguised as real dataset samples. Upload your ZIP archive (2 Grade A, 18 Grade B, 1 Unlabelled) above to inspect actual image files and label the unlabelled specimen.
            </p>
          </div>
        ) : filteredImages.length === 0 ? (
          <div className="py-10 text-center text-xs text-[#55695A]">
            No images match the selected filter ({filterCat}).
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
            {filteredImages.map((img) => (
              <div
                key={img.id}
                className="border border-[#DDE5DE] rounded-xl overflow-hidden bg-[#F8FAF8] flex flex-col"
              >
                <div className="aspect-4/3 bg-[#EDF2ED] overflow-hidden">
                  <img
                    src={img.previewDataUrl ?? `/api/dataset/image/${img.id}`}
                    alt={img.filename}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover"
                  />
                </div>
                <div className="p-3 space-y-2 flex-1 flex flex-col justify-between">
                  <div>
                    <p className="text-xs font-semibold text-[#111C14] truncate" title={img.relPath}>
                      {img.filename}
                    </p>
                    <p className="text-[11px] font-mono-tabular text-[#55695A]">
                      {img.width}&times;{img.height}px · {(img.sizeBytes / 1024).toFixed(0)} KB
                    </p>
                  </div>

                  <div className="flex items-center gap-1.5 pt-1">
                    <Tag className="w-3.5 h-3.5 text-[#55695A] shrink-0" />
                    <select
                      value={img.label}
                      onChange={(e) => handleRelabel(img.id, e.target.value as DatasetCategory)}
                      aria-label={`Assign label for ${img.filename}`}
                      className="w-full px-2 py-1 rounded border border-[#CBD7CC] bg-white text-xs text-[#111C14]"
                    >
                      {CATEGORIES.map((cat) => (
                        <option key={cat} value={cat}>
                          {cat}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
