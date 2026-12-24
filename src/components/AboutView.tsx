import { ALL_GRADES, GRADE_DESCRIPTIONS } from '../types/areca';

export function AboutView() {
  return (
    <div className="space-y-8">
      <section className="bg-white border border-[#DDE5DE] rounded-xl p-6 sm:p-8 space-y-4">
        <h2 className="text-xl font-bold text-[#111C14]">
          ArecaGrade — AI-Powered Arecanut Quality Detection &amp; Grading
        </h2>
        <p className="text-sm text-[#36493B] leading-relaxed max-w-3xl">
          ArecaGrade is an agricultural computer vision and deep learning platform designed to standardize post-harvest external quality assessment of arecanuts. It pairs deterministic pixel-level image suitability and defect inspection with a MobileNetV2 transfer learning classifier built in Python, TensorFlow/Keras, OpenCV, and FastAPI.
        </p>
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-4">
          <h3 className="text-lg font-semibold text-[#111C14]">Engineering Methodology</h3>
          <ol className="space-y-3 text-sm text-[#36493B]">
            <li>
              <span className="font-semibold text-[#111C14]">1. Dataset Integrity Audit:</span>{' '}
              Every uploaded ZIP dataset is scanned for corrupted image headers, exact SHA-256 duplicates, and perceptual dHash near-duplicates prior to splitting. Unlabelled images are never auto-labelled.
            </li>
            <li>
              <span className="font-semibold text-[#111C14]">2. Leakage-Free Splitting &amp; Augmentation:</span>{' '}
              Unique labelled images are split stratified (70% train / 15% validation / 15% test). Data augmentation (flips, rotations, zoom, contrast) is restricted exclusively to the training split.
            </li>
            <li>
              <span className="font-semibold text-[#111C14]">3. OpenCV Pre-Screening:</span>{' '}
              Each uploaded image is checked for blur (Laplacian variance), exposure brightness, minimum resolution, and foreground arecanut color/shape plausibility before model inference.
            </li>
            <li>
              <span className="font-semibold text-[#111C14]">4. MobileNetV2 Transfer Learning:</span>{' '}
              Trained using balanced class weights and 2-phase fine-tuning. Predictions below 70% confidence or for untrained classes are withheld safely.
            </li>
          </ol>
        </div>

        <div className="bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-4">
          <h3 className="text-lg font-semibold text-[#111C14]">Provisional Quality Grade Standards</h3>
          <div className="space-y-3">
            {ALL_GRADES.map((grade) => (
              <div key={grade} className="p-3.5 rounded-lg bg-[#F6F9F6] border border-[#E6ECE6]">
                <p className="text-sm font-semibold text-[#14532D]">{grade}</p>
                <p className="mt-1 text-xs text-[#36493B] leading-relaxed">
                  {GRADE_DESCRIPTIONS[grade]}
                </p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-3">
          <h3 className="text-lg font-semibold text-[#111C14]">Technology Stack</h3>
          <dl className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded-lg bg-[#F8FAF8] border border-[#E6ECE6]">
              <dt className="font-semibold text-[#111C14]">Frontend Dashboard</dt>
              <dd className="mt-1 text-[#475A4C]">React 19, TypeScript, Tailwind CSS</dd>
            </div>
            <div className="p-3 rounded-lg bg-[#F8FAF8] border border-[#E6ECE6]">
              <dt className="font-semibold text-[#111C14]">Web &amp; CV Gateway</dt>
              <dd className="mt-1 text-[#475A4C]">Node.js, Express, Sharp, AdmZip</dd>
            </div>
            <div className="p-3 rounded-lg bg-[#F8FAF8] border border-[#E6ECE6]">
              <dt className="font-semibold text-[#111C14]">ML Inference API</dt>
              <dd className="mt-1 text-[#475A4C]">Python 3, FastAPI, Uvicorn</dd>
            </div>
            <div className="p-3 rounded-lg bg-[#F8FAF8] border border-[#E6ECE6]">
              <dt className="font-semibold text-[#111C14]">Deep Learning &amp; CV</dt>
              <dd className="mt-1 text-[#475A4C]">TensorFlow/Keras MobileNetV2, OpenCV, NumPy, Pandas, scikit-learn</dd>
            </div>
          </dl>
        </div>

        <div className="bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-3">
          <h3 className="text-lg font-semibold text-[#111C14]">Scientific Scope &amp; Limitations</h3>
          <ul className="space-y-2 text-xs text-[#36493B] leading-relaxed">
            <li>
              &bull; External RGB photography evaluates visible husk coloration, surface spots, cracks, and shape only; it cannot detect internal kernel rot, hidden insect boring, or internal moisture levels.
            </li>
            <li>
              &bull; Classes without sufficient expert-labelled examples remain marked <span className="font-mono-tabular font-semibold">NOT TRAINED</span> rather than forcing guesses.
            </li>
            <li>
              &bull; Model accuracy metrics reflect held-out test set evaluation only; training accuracy is never presented as generalization performance.
            </li>
          </ul>
        </div>
      </section>
    </div>
  );
}
