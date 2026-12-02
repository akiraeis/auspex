/*
 * bird_sound.js = birdsong sound engine and musical flock
 *
 * soloist (followed bird) call model: 
 * 	 - word = which field it is reporting
 * 	 - pitch+repeats = how strong that field is
 * 	 - reports one field/bar (weighted by strength)
 * 
 * flock chorus parameters, quartal/quintal voicings alternate every 2 bars
 *   1. light/TOD = scale 
 * 	   - dawn = melodic minor
 * 		 - day = melodic major
 * 		 - dusk = harmonic major 
 * 		 - night = harmonic major
 *   2. flock (centroid) 
 * 		 - pollution+noise combined = lower-triad root
 * 		 - wind 1D vector along bird heading = gap between lower/upper triads (in scale degree distances)
 * 		 - behavioral state = determines steps N and onsets k for Euclidean rhythm arpeggiation of chords
 */
window.BirdSound = (function() {
	'use strict';

	// samples are embedded as base64 data-URIs by export_web.py 
	// the .wav filenames below are a fallback
	var SOLOIST_FILE = 'soloist.wav',
			SOLOIST_ROOT = 'G4';
	// LO = the low/bottom chord (arpeggiated at rhythm A), HI = the high/top chord (arpeggiated at rhythm B)
	// set each root to that sample's actual recorded pitch
	var BG_LO_FILE = 'background_lo.wav',
			BG_LO_ROOT = 'G5'; // low sample pitch
	var BG_HI_FILE = 'background_hi.wav',
			BG_HI_ROOT = 'G5'; // high sample pitch
	var BG_OCT = -12;

	// pitch setup
	var NOTE_NAMES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']; // 12-TET
	var TONIC = 60;
	var pc = function(m) {
			return ((m % 12) + 12) % 12;
	};
	var pcName = function(m) {
			return NOTE_NAMES[pc(m)];
	};
	var noteName = function(m) {
			return pcName(m) + (Math.floor(m / 12) - 1);
	};
	var pentatonic = function(s) {
			return [0, 1, 2, 4, 5].map(function(i) {
					return s[i];
			});
	};

	/**
	 * Convert a scale degree into semitones above the tonic
	 * - `s` stores each scale degree as its semitone offset from the tonic
	 * - scale degrees start from 0
	 * - scale degrees wrap through the scale and add an octave when they cross its end
	 */
	function degToSemis(s, d) {
			var n = s.length;
			return s[((d % n) + n) % n] + 12 * Math.floor(d / n);
	}
	
	/**
	 * Build a chord by taking successive scale degrees separated by `step`
	 * - `step` is measured in scale-degree positions (as opposed to semitones)
	 * - examples:
	 * 	 - step = 2 yields tertian harmony
	 * 	 - step = 3 yields quartal voicings
	 * 	 - step = 4 yields quintal voicings
	 */
	function diatonicChord(s, deg, step, n) {
			var o = [];
			for (var i = 0; i < n; i++) o.push(degToSemis(s, deg + i * step));
			return o;
	}

	/**
	 * Convert a pentatonic scale degree into semitones above the tonic
	 * - pentatonic scale degrees start from 1
	 */
	function pentDegToSemis(p, d) {
			var n = p.length;
			return p[((d - 1) % n + n) % n] + 12 * Math.floor((d - 1) / n);
	}

	/**
	 * Generate an n-step Euclidean rhythm containing k onsets
	 * - distributes k onsets as evenly as possible across n steps
	 * - Euclidean rhythm algorithm
	 * 	 - starts with `n` empty steps stored in the `pattern` array
	 * 	 - walk through each step, adding `k` to a running value `hitProgress`
	 * 	 - whenever that value reaches or surpasses `n`, put `1` on that step and subtract `n` from the running value
	 * 	 - this naturally spreads `k` hits as evenly as possible across the `n` steps
	 * - the returned pattern is rotated so its first onset occurs at index 0
	 */
	function euclid(k, n) {
			// clamp the requested number of onsets to the valid range [0, n]
			k = Math.max(0, Math.min(n, k | 0));
			var pattern = new Array(n).fill(0),
					hitProgress = 0;

			// evenly distribute onsets
			for (var i = 0; i < n; i++) {
					hitProgress += k;
					if (hitProgress >= n) {
							hitProgress -= n;
							pattern[i] = 1;
					}
			}

			// rotate pattern so first onset becauses the downbeat (at idx 0)
			if (k > 0) {
					var firstHitIdx = pattern.indexOf(1);
					if (firstHitIdx > 0) return pattern.slice(firstHitIdx).concat(pattern.slice(0, firstHitIdx));
			}
			return pattern;
	}

	// pitch scale mappings for four time-of-day phases
	// these indices are 0 = dawn, 1 = day, 2 = dusk, 3 = night.
	var PHASES = [{
					name: 'dawn: m-min',
					scale: [0, 2, 3, 5, 7, 9, 11]
			}, // 0
			{
					name: 'day: m-maj',
					scale: [0, 2, 4, 5, 7, 9, 11]
			}, // 1
			{
					name: 'dusk: h-maj',
					scale: [0, 2, 4, 5, 7, 8, 11]
			}, // 2
			{
					name: 'night: h-min',
					scale: [0, 2, 3, 5, 7, 8, 11]
			}, // 3
	];

	// Euclidean rhythm parameters for each behavioral state
	// N = steps, onsetsA and onsetsB = number of onsets (k) for lower and upper chords respectively
	var RHYTHM = { // by state index: FORAGE=0, TRANSIT=1, MURMURATION=2, DESCENT=3, ROOST=4
			0: {
					N: 8,
					onsetsA: 5,
					onsetsB: 3
			}, // forage
			1: {
					N: 9,
					onsetsA: 4,
					onsetsB: 5
			}, // transit
			2: {
					N: 16,
					onsetsA: 5,
					onsetsB: 7
			}, // murmuration
			3: {
					N: 7,
					onsetsA: 3,
					onsetsB: 2
			}, // descent
			4: {
					N: 12,
					onsetsA: 3,
					onsetsB: 4
			}, // roost
	};

	// relative pentatonic scale-degree contours used as four environmental words
	// the contour shape identifies which field is being reported
	var WORDS = {
			pollution: [0, 2, 1],
			noise: [0, -2, -1],
			wind: [0, 2, 0, 1],
			temperature: [0, -2, 0, -1]
	};
	
	// fields that can be selected as the soloist's reported environmental word
	var FIELD_KEYS = ['pollution', 'noise', 'wind', 'temperature'];

	var clamp01 = function(x) {
			return Math.max(0, Math.min(1, x));
	};

	// temperature field ships as raw Celsius -> map the expected [TEMP_MIN, TEMP_MAX] to [0, 1]
	var TEMP_MIN = 5,
			TEMP_MAX = 15;

	// ----	
	// RUNTIME STATE
	
	// SIMULATION INPUTS
	// these references are populated by init() and used to sample the exported fields
	var simData, THREE, Tone;
	var windField = null,
			scalarFields = null,
			windMagnitudeRef = 1;
	var currentInputs = null,
			currentPhaseIdx = 1;

	// AUDIO ENGINE STATE
	var started = false,
			soundOn = false,
			repeatId = null,
			reverb = null,
			limiter = null;
	var bird = null,
			bgLo = null,
			bgHi = null; // soloist, LO (bottom triad), HI (top triad)
	var soloistSampler = null,
			bgLoSampler = null,
			bgHiSampler = null,
			soloistReady = false,
			bgLoReady = false,
			bgHiReady = false;

	// separate gains for the .wav samples vs the synth sounds
	var sampleGains = {
			bird: -20,
			bg: -1
	};
	var synthGains = {
			bird: -18,
			bg: -18
	};
	var reinforceGain = -50; // gain for doubled flock synths played under the samples
	var useSoloistSamples = false,
		useChorusSamples = false,
		stalled = false, // stall = sim paused
		lastFrameStamp = 0; // synth by default; toggle samples in the panel

	// VOCALIZATION ANIMATION (per-bird beak opening driven by birdsong)
	var vocalOpen = null; // Float32Array(N), beak opening amount [0,1] per bird
	var vocalN = 0; // bird count (from last onFrame)
	var vocalStates = null; // reference to per-bird state array
	var vocalFollowIdx = -1; // followed bird index
	var OPEN_DECAY = 0.82; // per-frame multiplicative decay 
	var OPEN_FLOCK_FRAC = 0.15; // fraction of non-roosting birds that open beak per background onset

	// LATCHED MUSICAL STATE
	// these values describe what the sound engine is currently playing
	// they are updated at bar boundaries by latchMeasure()
	var posInBar = 0,
			currentN = 12,
			measureCount = 0,
			voicing = 'qua';
	var scale = PHASES[1].scale,
			pent = pentatonic(scale);
	var bgRoot = 0,
			bgGap = 3,
			bottomTriad = [],
			topTriad = [],
			bottomTriadIdx = 0,
			topTriadIdx = 0,
			patternA = euclid(3, 12),
			patternB = euclid(4, 12);
	var solSeq = [],
			solIdx = 0,
			solInfo = null;
	var bottomTriadNoteAt = [],
			topTriadNoteAt = [],
			soloistNoteAt = [];
	var sounding = new Map();

	/**
	 * Scalar field sampling
	 * - uses trilinear interpolation
	 */
	function fScalar(name, x, y, z) {
			if (!scalarFields || !scalarFields.fields[name]) return 0;
			var width = scalarFields.dims[0],
					height = scalarFields.dims[1],
					depth = scalarFields.dims[2],
					arr = scalarFields.fields[name];
			var gx = Math.max(0, Math.min(width - 1.001, (x - scalarFields.origin[0]) / scalarFields.spacing));
			var gy = Math.max(0, Math.min(height - 1.001, (y - scalarFields.origin[1]) / scalarFields.spacing));
			var gz = Math.max(0, Math.min(depth - 1.001, (z - scalarFields.origin[2]) / scalarFields.spacing_z));
			var x0 = gx | 0,
					y0 = gy | 0,
					z0 = gz | 0,
					fx = gx - x0,
					fy = gy - y0,
					fz = gz - z0,
					val = 0;

			// use trilinear interpolation to lend the eight neighboring voxels
			// this is so field values changes smoothly as the bird moves through the exported grid
			for (var dz = 0; dz < 2; dz++)
					for (var dy = 0; dy < 2; dy++)
							for (var dx = 0; dx < 2; dx++) {
									var g = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz);
									val += arr[(x0 + dx) + width * ((y0 + dy) + height * (z0 + dz))] * g;
							}
			return val;
	}

	/**
	 * Wind vector field sampling
	 * - uses trilinear interpolation
	 */
	function sampleWind(x, y, z) {
			if (!windField) return [0, 0, 0];
			var width = windField.dims[0],
					height = windField.dims[1],
					depth = windField.dims[2];
			var gx = Math.max(0, Math.min(width - 1.001, (x - windField.origin[0]) / windField.spacing));
			var gy = Math.max(0, Math.min(height - 1.001, (y - windField.origin[1]) / windField.spacing));
			var gz = Math.max(0, Math.min(depth - 1.001, (z - windField.origin[2]) / windField.spacing_z));
			var x0 = gx | 0,
					y0 = gy | 0,
					z0 = gz | 0,
					fx = gx - x0,
					fy = gy - y0,
					fz = gz - z0,
					u = 0,
					v = 0,
					w = 0;

			// use trilinear interpolation to lend the eight neighboring voxels
			// this is so field values changes smoothly as the bird moves through the exported grid
			for (var dz = 0; dz < 2; dz++)
					for (var dy = 0; dy < 2; dy++)
							for (var dx = 0; dx < 2; dx++) {
									var g = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz),
											id = (x0 + dx) + width * ((y0 + dy) + height * (z0 + dz));
									u += windField.u[id] * g;
									v += windField.v[id] * g;
									w += windField.w[id] * g;
							}
			return [u, v, w];
	}

	/**
	 * Signed wind at a position and express it relative to the bird/flock heading
	 * - `rel` = signed directional alignment
	 * 	 - headwind = -1
	 * 	 - crosswind = 0
	 * 	 - tailwind = +1
	 * - `mag` = wind magnitude normalized to the strongest wind in the exported field
	 */
	function relAlong(vx, vy, vz, x, y, z) {
			var w = sampleWind(x, y, z),
					wm = Math.hypot(w[0], w[1], w[2]);
			var vm = Math.hypot(vx, vy, vz);
			if (wm < 1e-6 || vm < 1e-6) return {
					rel: 0,
					mag: 0
			};
			var rel = (w[0] * vx + w[1] * vy + w[2] * vz) / (wm * vm); // cos angle
			return {
					rel: rel,
					mag: Math.min(1, wm / windMagnitudeRef)
			};
	}

	/**
	 * Per-frame, sample the sim, store inputs for the next bar latch (i.e. take a snapshot and hold it fixed)
	 * - `f` stores the current simulation frame, `fi` is the index of that frame
	 * - positions/velocities stored as flat XYZ arrays, so bird i occupies indices 3*i, 3*i+1, 3*i+2
	 */
	function onFrame(f, followBird, fi) {
		if (!f || !f.p) return;
		lastFrameStamp = performance.now(); // sim advanced this frame (used to detect pause)
		var p = f.p, // positions
				v = f.v, // velocities
				s = f.s, // bird behavioral state
				N = p.length / 3; // number of birds

		// store references for tick() and decay existing beak opening values
		vocalN = N;
		vocalStates = s;
		vocalFollowIdx = followBird;
		if (!vocalOpen || vocalOpen.length !== N) vocalOpen = new Float32Array(N);
		for (var gi = 0; gi < N; gi++) vocalOpen[gi] *= OPEN_DECAY;

		// CENTROID POSITION + VELOCITY
		// reduce the individual bird positions and velocities to flock-level centroid quantities
		// these centroid quantities drive the background/chorus
		var cx = 0,
				cy = 0,
				cz = 0,
				cvx = 0,
				cvy = 0,
				cvz = 0;
			
		// bird i occupies indices 3*i, 3*i+1, 3*i+2 because pos/vel stored as flat XYZ arrays
		for (var i = 0; i < N; i++) {
				var j = i * 3;
				cx += p[j];
				cy += p[j + 1];
				cz += p[j + 2];
				if (v) {
						cvx += v[j];
						cvy += v[j + 1];
						cvz += v[j + 2];
				}
		}
		cx /= N;
		cy /= N;
		cz /= N;
		cvx /= N;
		cvy /= N;
		cvz /= N;
		
		// HISTOGRAM OF FLOCK BEHAVIORAL STATE
		// count how many birds occupy each behavioral state
		// the most common state controls the background rhythm length and rhythm-A density
		var hist = [0, 0, 0, 0, 0];
		for (var k = 0; k < N; k++) hist[s[k] | 0]++;
		var flockState = 0,
				bestc = -1;
		for (var q = 0; q < 5; q++)
				if (hist[q] > bestc) { // ties are resolved in favor of the lower state index because only > is used
						bestc = hist[q];
						flockState = q;
				}

		// read the simulation's light level, light determines the broad day/night distinction
		var L = (typeof f.l === 'number') ? f.l : 1;

		// dayLen is the number of simulation seconds in a full day
		var dayLen = (simData.n_frames * simData.dt) / Math.max(simData.n_days, 1e-6);

		// express the current simulation frame as a fraction of one simulated day
		// timePhase is normalized to [0,1) i.e. 0 = start of sim day, 0.5 = midpt, values near 1 = end of day
		var timePhase = ((fi * simData.dt / dayLen) + (simData.day_phase_start || 0)) % 1.0;

		// light level determines day/night
		// when light is intermediate (ambiguous), simulation time is used to distinguish dawn from dusk
		var phase;
		if (L > 0.6) {
				phase = 1; // day
		} else if (L < 0.35) {
				phase = 3; // night
		} else {
				// first half of the day = dawn, second half = dusk.
				phase = (timePhase < 0.5) ? 0 : 2;
		}

		// followed bird
		var following = (followBird >= 0 && followBird < N),
				bi = following ? followBird * 3 : 0;

		// flock-level wind relative to the flock's mean heading
		// rel = signed alignment (-1 headwind to +1 tailwind)
		// mag = normalized wind magnitude
		var cRel = relAlong(cvx, cvy, cvz, cx, cy, cz);

		// convert raw simulation frame into compact musical snapshot
		// snapshot the environmental and behavioral information needed by the next bar
		// these values are sampled continuously per frame but consumed musically only when latchMeasure() starts a new bar, keeping each bar internally consistent
		// c_ values describe the flock centroid, b_ values describe the followed (soloist) bird
		// values are normalized here so the musical mapping dos not ned to know abt the sim's raw field units
		currentInputs = {
				phase: phase,
				cPoll: clamp01(fScalar('pollution', cx, cy, cz)),
				cNoise: clamp01(fScalar('noise', cx, cy, cz)),
				cWind: cRel.mag,
				cRelWind: cRel.rel,
				flockState: flockState,
				following: following,
				birdState: following ? (s[followBird] | 0) : 4,
				bPoll: following ? clamp01(fScalar('pollution', p[bi], p[bi + 1], p[bi + 2])) : 0,
				bNoise: following ? clamp01(fScalar('noise', p[bi], p[bi + 1], p[bi + 2])) : 0,
				bWind: following ? relAlong(v ? v[bi] : 0, v ? v[bi + 1] : 0, v ? v[bi + 2] : 0, p[bi], p[bi + 1], p[bi + 2]).mag : 0,
				bTemp: following ? clamp01((fScalar('temperature', p[bi], p[bi + 1], p[bi + 2]) - TEMP_MIN) / (TEMP_MAX - TEMP_MIN)) : 0,
		};
	}

	/**
	 * Convert the latest simulation snapshot into the musical state for the upcoming bar (once per bar so each bar is internally consistent)
	 *
	 * mapping:
	 * - time of day = scale
	 * - pollution/noise = bottom-chord root
	 * - relative wind = gap between bottom/top chords (in scale-permitted steps)
	 * - flock behavioral state = bar length + rhythm A
	 * - followed-bird behavioral state = rhythm B
	 * - followed-bird fields = soloist word
	 */
	function latchMeasure() {
			var inputs = currentInputs || { // NOTE: c = flock centroid, b = bird
					phase: 1,
					cPoll: 0.2,
					cNoise: 0.15,
					cWind: 0.4,
					cRelWind: -0.3,
					flockState: 2,
					following: false,
					birdState: 4,
					bPoll: 0.3,
					bNoise: 0.2,
					bWind: 0.3,
					bTemp: 0.5
			};
			scale = PHASES[inputs.phase].scale;
			pent = pentatonic(scale);
			currentPhaseIdx = inputs.phase; // latched (what's actually playing)
			voicing = (Math.floor(measureCount / 2) % 2 === 0) ? 'qua' : 'qui';
			var chordStep = (voicing === 'qua') ? 3 : 4; // quartal voicings skip 2 scale degrees btw chord tones, quintal voicings skip 3

			// pollution and noise are averaged into a single [0,1] environmental load, then quantized to one of seven scale degrees [0,6] for the lower chord root
			bgRoot = Math.round(((inputs.cPoll + inputs.cNoise) / 2) * 6);

			// wind orientation controls the separation between the lower and upper chords
			// strong tailwind (positive relative wind) produces a smaller gap, strong headwind produces a larger gap, weak tailwind/headwind are in between
			// i.e. from smaller to bigger gap: strong tailwind <-> weak tailwind <-> weak headwind <-> strong headwind
			var along = inputs.cRelWind * inputs.cWind; // wind alignment
			bgGap = 1 + Math.round(((1 - along) / 2) * 5);

			// build the lower and upper three-note chords from scale degrees, then shift them into the desired MIDI register and sort the resulting pitches
			bottomTriad = diatonicChord(scale, bgRoot, chordStep, 3).map(function(x) {
					return TONIC + BG_OCT + x;
			}).sort(function(a, b) {
					return a - b;
			});
			topTriad = diatonicChord(scale, bgRoot + 2 * chordStep + bgGap, chordStep, 3).map(function(x) {
					return TONIC + BG_OCT + x;
			}).sort(function(a, b) {
					return a - b;
			});
			var flockRhythm = RHYTHM[inputs.flockState] || RHYTHM[2],
					birdRhythm = RHYTHM[inputs.birdState] || RHYTHM[4];
			
			// rhythm A belongs to the flock-level lower chord and determines the bar's step count
			// rhythm B belongs to the upper chord: when following a bird, its behavioral state supplies the B-rhythm density, otherwise the flock state supplies it
			currentN = flockRhythm.N;
			patternA = euclid(flockRhythm.onsetsA, currentN);
			patternB = euclid((inputs.following ? birdRhythm : flockRhythm).onsetsB, currentN);
			bottomTriadIdx = 0;
			topTriadIdx = 0;

			// per-step note assignment (for the Toussaint ring visualization)
			// i.e. precompute which pitch occurs at each onset so the UI can display the same structure that the audio engine will play
			bottomTriadNoteAt = new Array(currentN).fill(null);
			topTriadNoteAt = new Array(currentN).fill(null);
			var bottomTriadNoteIdx = 0, // which note within the bottom triad comes next
					topTriadNoteIdx = 0; // which note within the top triad come next
			for (var stepIndex = 0; stepIndex < currentN; stepIndex++) {
					if (patternA[stepIndex] && bottomTriad.length) bottomTriadNoteAt[stepIndex] = bottomTriad[(bottomTriadNoteIdx++) % 3];
					if (patternB[stepIndex] && topTriad.length) topTriadNoteAt[stepIndex] = topTriad[(topTriadNoteIdx++) % 3];
			}

			// soloist constructs one environmental word every two bars
			// - field identity = contour shape
			// - field strength = starting pitch / word transposition
			// the phrase is placed on rhythm-A onsets and can continue across bar boundaries (so it doesn't get truncated because bar ends)
			if (measureCount % 2 === 0) {
					if (inputs.following && inputs.birdState !== 4) { // 4 = ROOST: a roosting bird stays silent
							var fieldValues = {
									pollution: inputs.bPoll,
									noise: inputs.bNoise,
									wind: inputs.bWind,
									temperature: inputs.bTemp
							};
							var field = weightedPick(fieldValues),
									fieldStrength = fieldValues[field];
							var startDeg = 1 + Math.round(fieldStrength * 4);
							solSeq = WORDS[field].map(function(rel) {
									return startDeg + rel;
							});
							solInfo = {
									field: field,
									fieldStrength: fieldStrength,
									startDeg: startDeg
							};
					} else {
							solSeq = [];
							solInfo = null;
					}
					solIdx = 0; // reset only when a new phrase starts
			}

			// mark this bar's onsets that carry phrase notes, from the current position in the phrase
			soloistNoteAt = new Array(currentN).fill(null);
			var phraseIndex = solIdx;
			for (var stepIndex = 0; stepIndex < currentN; stepIndex++) {
					if (patternA[stepIndex] && phraseIndex < solSeq.length) {
							soloistNoteAt[stepIndex] = TONIC + pentDegToSemis(pent, solSeq[phraseIndex]);
							phraseIndex++;
					}
			}
			measureCount++;
	}

	/**
	 * Choose which environmental field the followed bird reports
	 * - selection probability increases with field strength
	 * - BUT `minimumWeight` floor prevents weak fields from becoming impossible to detect
	 */
	function weightedPick(fieldValues) {
			var minimumWeight = 0.15,
					weights = FIELD_KEYS.map(function(k) {
							return fieldValues[k] + minimumWeight;
					});
			var totalWeight = weights.reduce(function(a, b) {
							return a + b;
					}, 0),
					randomWeight = Math.random() * totalWeight;
			for (var i = 0; i < FIELD_KEYS.length; i++) {
					if ((randomWeight -= weights[i]) <= 0) return FIELD_KEYS[i];
			}
			return FIELD_KEYS[FIELD_KEYS.length - 1];
	}

	// AUDIO
	var noteOf = function(m) {
			return Tone.Frequency(m, 'midi').toNote();
	};
	var flash = function(m, ms) {
			sounding.set(m, performance.now() + ms);
	};

	/**
	 * Play the soloist using the sampled recording when samples are enabled and loaded, otherwise use the synthesized bird voice
	 * - `m` is the MIDI note number, it is converted to a Tone.js note name before playback
	 */
	function playBird(m, t, vel) {
		(useSoloistSamples && soloistReady ? soloistSampler : bird).triggerAttackRelease(noteOf(m), '8n', t, vel);
		flash(m, 240);
	}

	/**
	 * Play the lower flock voice
	 * - with samples enabled, the recorded sample is the main sound and the synth is retained at very low gain as timbral reinforcement
	 */
	function playBgLo(m, t, vel) {
		var n = noteOf(m);
		if (useChorusSamples && bgLoReady) {
			bgLoSampler.triggerAttackRelease(n, '8n', t, vel);
			bgLo.volume.value = reinforceGain;
			bgLo.triggerAttackRelease(n, '8n', t, vel);
		} else {
			bgLo.volume.value = synthGains.bg + 2;
			bgLo.triggerAttackRelease(n, '8n', t, vel);
		}
		flash(m, 220);
	}

	/**
	 * Play the upper flock voice
	 * - with samples enabled, the recorded sample is the main sound and the synth is retained at very low gain as timbral reinforcement
	 */
	function playBgHi(m, t, vel) {
		var n = noteOf(m);
		if (useChorusSamples && bgHiReady) {
			bgHiSampler.triggerAttackRelease(n, '8n', t, vel);
			bgHi.volume.value = reinforceGain;
			bgHi.triggerAttackRelease(n, '8n', t, vel);
		} else {
			bgHi.volume.value = synthGains.bg;
			bgHi.triggerAttackRelease(n, '8n', t, vel);
		}
		flash(m, 220);
	}

	/**
	 * Build the three musical voices and their shared effects chain
	 * - effects chain = voice -> reverb -> limiter -> destination
	 * 	 - all voices share one reverb/limiter chain so the three voices occupy the same acoustic space 
	 * 	 - limiter prevents summed peaks from clipping
	 * - the bird voice is the soloist, bgLo/bgHi form the lower and upper flock voices
	 */
	function buildAudio() {
			limiter = new Tone.Limiter(-1).toDestination();
			reverb = new Tone.Reverb({
					decay: 4.5,
					wet: 0.26
			}).connect(limiter);
			bird = new Tone.PolySynth(Tone.Synth, {
					oscillator: {
							type: 'sine'
					},
					envelope: {
							attack: 0.004,
							decay: 1.4,
							sustain: 0,
							release: 1.6
					}
			}).connect(reverb);
			bird.volume.value = synthGains.bird;
			bgLo = new Tone.PolySynth(Tone.Synth, {
					oscillator: {
							type: 'sine'
					},
					envelope: {
							attack: 0.005,
							decay: 0.35,
							sustain: 0,
							release: 0.4
					}
			}).connect(reverb);
			bgLo.volume.value = synthGains.bg;
			bgHi = new Tone.PolySynth(Tone.Synth, {
					oscillator: {
							type: 'triangle'
					},
					envelope: {
							attack: 0.005,
							decay: 0.3,
							sustain: 0,
							release: 0.35
					}
			}).connect(reverb);
			bgHi.volume.value = synthGains.bg;

			// prefer embedded samples generated by export_web.py so the exported viewer works without a local web server
			// but fall back to external .wav files when no embedded data exists
			try {
					// embedded base64 data-URIs (from export_web.py), o/w fall back to files
					var solUrl = (typeof SOLOIST_B64 !== 'undefined' && SOLOIST_B64) ? SOLOIST_B64 : SOLOIST_FILE;
					var loUrl = (typeof BG_LO_B64 !== 'undefined' && BG_LO_B64) ? BG_LO_B64 : BG_LO_FILE;
					var hiUrl = (typeof BG_HI_B64 !== 'undefined' && BG_HI_B64) ? BG_HI_B64 : BG_HI_FILE;
					soloistSampler = new Tone.Sampler({
							urls: {
									[SOLOIST_ROOT]: solUrl
							},
							onload: function() {
									soloistReady = true;
							}
					}).connect(reverb);
					soloistSampler.volume.value = sampleGains.bird;
					bgLoSampler = new Tone.Sampler({
							urls: {
									[BG_LO_ROOT]: loUrl
							},
							onload: function() {
									bgLoReady = true;
							}
					}).connect(reverb);
					bgLoSampler.volume.value = sampleGains.bg;
					bgHiSampler = new Tone.Sampler({
							urls: {
									[BG_HI_ROOT]: hiUrl
							},
							onload: function() {
									bgHiReady = true;
							}
					}).connect(reverb);
					bgHiSampler.volume.value = sampleGains.bg;
			} catch (e) {
					console.warn('bird_sound: samples not loaded', e);
			}
	}

	/**
	 * Advance the Tone.Transport by one musical step
	 * - at the start of each bar, latch a new musical state from the latest simulation frame
	 * - rhythm A triggers the lower chord and soloist, rhythm B triggers the upper chord
	 * - Tone.Transport calls this at every 16th-note subdivision
	 * 	 - `posInBar` indexes the current Euclidean pattern, when it reaches `currentN`, the next call begins a new bar and latchMeasure() captures a fresh simulation snapshot
	 */
	function tick(time) {
		if (posInBar === 0) latchMeasure();
		var step = posInBar;
		var bgFired = false;
		if (patternA[step] && bottomTriad.length) {
				playBgLo(bottomTriad[bottomTriadIdx % 3], time, 0.55);
				bottomTriadIdx++;
				bgFired = true;
		} // LO = bottom triad
		if (patternB[step] && topTriad.length) {
				playBgHi(topTriad[topTriadIdx % 3], time, 0.55);
				topTriadIdx++;
				bgFired = true;
		} // HI = top triad
		if (patternA[step] && solIdx < solSeq.length) {
				playBird(TONIC + pentDegToSemis(pent, solSeq[solIdx]), time, 0.9);
				solIdx++;
				// soloist beak opening: followed bird opens beak when singing
				if (vocalOpen && vocalFollowIdx >= 0 && vocalFollowIdx < vocalN) {
						vocalOpen[vocalFollowIdx] = 1.0;
				}
		}
		// flock beak opening: pick random non-roosting birds to exhibit beak opening corresponding to chorus
		if (bgFired && vocalOpen && vocalN > 0) {
			var nPick = Math.max(1, Math.round(vocalN * OPEN_FLOCK_FRAC));
			for (var q = 0; q < nPick; q++) {
				var ri = (Math.random() * vocalN) | 0;
				// don't trigger for soloist bird AND don't re-trigger a bird that's still open from a recent onset
				if (ri !== vocalFollowIdx && vocalOpen[ri] < 0.05) {
					vocalOpen[ri] = 0.7 + Math.random() * 0.3;
				}
			}
		}
		posInBar++;
		if (posInBar >= currentN) posInBar = 0;
	}

	// PANEL + BUTTON + TOUSSAINT NECKLACE
	var panel, ringSvg, readEl;
	
	/** 
	 * The Tone transport runs iff sound is on AND the sim isn't paused (stalled)
	 */
	function syncTransport() {
			if (!started) return;
			if (soundOn && !stalled) Tone.Transport.start();
			else Tone.Transport.pause();
	}

	/** 
	 * Build the HTML UI
	 */
	function buildUI() {
		var btn = document.createElement('button');
		btn.id = 'btn-sound';
		btn.textContent = 'sound';
		var cb = document.getElementById('color-btns');
		if (cb) cb.appendChild(btn);
		else document.body.appendChild(btn);
		panel = document.createElement('div');
		panel.style.cssText = 'display:none;position:fixed;right:10px;top:0;z-index:20;background:rgba(20,24,30,.82);color:#cdd;font:11px monospace;padding:10px;border-radius:6px;width:252px';
		panel.innerHTML =
		'<div style="margin-bottom:6px"><button id="bs-sound">sound: off</button> <button id="bs-solo-smp">solo smp: off</button> <button id="bs-bg-smp">chorus smp: off</button></div>' +
				'<div id="bs-read" style="white-space:pre-line;line-height:1.5;margin-bottom:6px"></div>' +
				'<svg id="bs-ring" viewBox="0 0 240 240" width="240" height="240" style="display:block"></svg>';
		document.body.appendChild(panel);
		panel.id = 'sound-panel';

		ringSvg = panel.querySelector('#bs-ring');
		readEl = panel.querySelector('#bs-read');
		
		btn.onclick = function() {
			panel.style.display = (panel.style.display === 'none' ? 'block' : 'none');
			stackPanels();
		}; // open/close the panel
			
		var sBtn = panel.querySelector('#bs-sound'),
		soloSmpBtn = panel.querySelector('#bs-solo-smp'),
		bgSmpBtn = panel.querySelector('#bs-bg-smp');

		sBtn.onclick = async function() { // the sound on/off lives inside the panel
				if (!started) {
						await Tone.start();
						buildAudio();
						await reverb.ready;
						started = true;
						latchMeasure();
						repeatId = Tone.Transport.scheduleRepeat(tick, '16n');
				}
				soundOn = !soundOn;
				syncTransport();
				sBtn.textContent = 'sound: ' + (soundOn ? 'on' : 'off');
		};
		soloSmpBtn.onclick = function() {
				useSoloistSamples = !useSoloistSamples;
				soloSmpBtn.textContent = 'solo smp: ' + (useSoloistSamples ? 'on' : 'off');
		};
		bgSmpBtn.onclick = function() {
				useChorusSamples = !useChorusSamples;
				bgSmpBtn.textContent = 'chorus smp: ' + (useChorusSamples ? 'on' : 'off');
		};
		requestAnimationFrame(drawUI);
	}

	/**
	 * Panel reports the musical state currently being played
	 * - NOTE: this is not necessarily the instantaneous simulation state, but rather the values latched for the current bar
	 */
	function drawUI() {
			if (started && soundOn) { // detect sim pause (onFrame stops arriving) and pause the sound with it
					var nowT = performance.now(),
							was = stalled;
					stalled = (nowT - lastFrameStamp) > 250;
					if (stalled !== was) syncTransport();
			}
			if (panel && panel.style.display !== 'none') {
					var flockRhythm = RHYTHM[currentInputs ? currentInputs.flockState : 2],
							birdRhythm = RHYTHM[currentInputs ? currentInputs.birdState : 4];
					var phraseTxt = solInfo ? solSeq.map(function(d) {
							return noteName(TONIC + pentDegToSemis(pent, d));
					}).join(' ') : '';
					var soloLine = solInfo ? (solInfo.field + ' str ' + solInfo.fieldStrength.toFixed(2)) :
							((currentInputs && currentInputs.following && currentInputs.birdState === 4) ? '(roosting — silent)' : '(not following)');
					readEl.innerHTML =
							'scale ' + PHASES[currentPhaseIdx].name + '   ' + (voicing === 'qua' ? 'quartal' : 'quintal') + '\n' +
							'bottom ' + bottomTriad.map(noteName).join(' ') + '\n' +
							'top    ' + topTriad.map(noteName).join(' ') + '\n' +
							'N=' + currentN + '  (A)=' + (flockRhythm ? flockRhythm.onsetsA : '-') + '  (B)=' + (((currentInputs && currentInputs.following) ? birdRhythm : flockRhythm) ? ((currentInputs && currentInputs.following) ? birdRhythm : flockRhythm).onsetsB : '-') + '\n' +
							'solo ' + soloLine + (phraseTxt ? '\nphrase ' + phraseTxt : '');
					drawRing();
			}
			requestAnimationFrame(drawUI);
	}

	/**
	 * Draw the Toussaint necklace diagram with pitches marked at respective onsets
	 * - step 0 is at the top, subsequent steps proceed clockwise around the ring
	 */
	function drawRing() {
		var cx = 120,
				cy = 120,
				N = currentN,
				current = posInBar % N,
				RA = 88,
				RB = 56;
		var svg = '<circle cx="120" cy="120" r="' + RA + '" fill="none" stroke="#2a303a"/><circle cx="120" cy="120" r="' + RB + '" fill="none" stroke="#2a303a"/>'; // downbeat = the white-outlined step-0 dots

		// each angular position represents one step in the current bar
		// outer ring = rhythm A / bottom chord
		// inner ring = rhythm B / top chord
		// the green inner marker identifies a soloist note occurring on the same step
		for (var i = 0; i < N; i++) {
				var a = -Math.PI / 2 + i / N * 2 * Math.PI,
						isCurrent = (i === current);
				var kx = cx + RA * Math.cos(a),
						ky = cy + RA * Math.sin(a),
						sx = cx + RB * Math.cos(a),
						sy = cy + RB * Math.sin(a);
				var kNote = bottomTriadNoteAt[i],
						tNote = topTriadNoteAt[i],
						soNote = soloistNoteAt[i];

				// rhythm A (outer, bottom triad, teal) + note-with-octave label
				var kf = kNote != null ? '#7fd6c0' : '#20242c';
				if (isCurrent && kNote != null) kf = '#f0c060';
				svg += '<circle cx="' + kx.toFixed(1) + '" cy="' + ky.toFixed(1) + '" r="' + (i === 0 ? 6.5 : 5) + '" fill="' + kf + '" stroke="' + (i === 0 ? '#cdd' : '#3a3f49') + '"/>';
				if (kNote != null) svg += '<text x="' + (cx + (RA + 16) * Math.cos(a)).toFixed(1) + '" y="' + (cy + (RA + 16) * Math.sin(a) + 3).toFixed(1) + '" text-anchor="middle" font-size="8" font-family="monospace" fill="#9fe0d0">' + noteName(kNote) + '</text>';

				// rhythm B (inner, top triad, blue) + note-with-octave label
				var tf = tNote != null ? '#a8c6ef' : '#20242c';
				if (isCurrent && tNote != null) tf = '#f0c060';
				svg += '<circle cx="' + sx.toFixed(1) + '" cy="' + sy.toFixed(1) + '" r="' + (i === 0 ? 5.5 : 4) + '" fill="' + tf + '" stroke="' + (i === 0 ? '#cdd' : '#3a3f49') + '"/>';
				if (tNote != null) svg += '<text x="' + (cx + (RB - 16) * Math.cos(a)).toFixed(1) + '" y="' + (cy + (RB - 16) * Math.sin(a) + 3).toFixed(1) + '" text-anchor="middle" font-size="8" font-family="monospace" fill="#bcd4f5">' + noteName(tNote) + '</text>';

				// soloist marker = bright-green dot just inside rhythm A, on the steps where the phrase is sung
				if (soNote != null) {
						var ex = cx + (RA - 15) * Math.cos(a),
								ey = cy + (RA - 15) * Math.sin(a);
						svg += '<circle cx="' + ex.toFixed(1) + '" cy="' + ey.toFixed(1) + '" r="4" fill="' + (isCurrent ? '#f0c060' : '#6fdf9f') + '" stroke="#123"/>';
				}
		}
		ringSvg.innerHTML = svg;
	}

	// INIT
	function init(_simData, _THREE, _Tone) {

		// store the exported simulation data and the external rendering/audio libraries supplied by the viewer
		simData = _simData;
		THREE = _THREE;
		Tone = _Tone;
		windField = simData.windfield || null;
		scalarFields = simData.scalarfields || null;

		// normalize wind magnitude against the strongest wind value in the exported field
		// this makes the acoustic wind mapping relative to the particular simulation rather than dependent on the absolute units/range of the wind field
		if (windField) {
				var maxWindMagnitude = 1e-3;
				for (var i = 0; i < windField.u.length; i++) {
						var m = Math.hypot(windField.u[i], windField.v[i], windField.w[i]);
						if (m > maxWindMagnitude) maxWindMagnitude = m;
				}
				windMagnitudeRef = maxWindMagnitude;
		}
		buildUI();
	}

	return {
		init: init,
		onFrame: onFrame,
		getVocalOpen: function() { return vocalOpen; }
	};
})();