/** One mood of the film as a soft chord: MIDI notes, filter brightness in Hz, share of airy noise. */
interface Pad {
  notes: number[];
  bright: number;
  air: number;
}

const MOODS: Record<string, Pad> = {
  calm: { notes: [38, 45, 54, 64], bright: 900, air: 0.15 },
  warm: { notes: [41, 48, 57, 64], bright: 1100, air: 0.1 },
  joyful: { notes: [48, 55, 64, 69], bright: 1800, air: 0.1 },
  wonder: { notes: [48, 55, 62, 66], bright: 1600, air: 0.2 },
  melancholy: { notes: [45, 52, 60, 67], bright: 800, air: 0.15 },
  tense: { notes: [38, 45, 51, 57], bright: 600, air: 0.3 },
  eerie: { notes: [48, 54, 58, 64], bright: 700, air: 0.35 },
  dark: { notes: [36, 43, 48, 51], bright: 400, air: 0.25 },
};

const LEVEL = 0.09;
const DUCKED = 0.25;
const FADE_S = 4;

/**
 * A quiet sound under the film that follows its mood: a slowly breathing chord and a little air,
 * made in the browser. Browsers only let it start after a key press or click (`start`).
 */
export class Ambience {
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private pad: { gain: GainNode; sources: AudioScheduledSourceNode[] } | null = null;
  private mood = "";
  private muted = false;
  private ducked = false;

  start(): void {
    if (this.context) return void this.context.resume();
    const context = (this.context = new AudioContext());
    const master = (this.master = context.createGain());
    master.gain.value = 0;
    master.connect(context.destination);

    // A soft echo gives the chord some room.
    const echo = context.createDelay();
    const tail = context.createGain();
    const soften = context.createBiquadFilter();
    echo.delayTime.value = 0.37;
    tail.gain.value = 0.42;
    soften.frequency.value = 1400;
    master.connect(echo).connect(soften).connect(tail).connect(echo);
    tail.connect(context.destination);

    this.level();
    if (this.mood) this.play(this.mood);
  }

  /** Crossfades to the pad of `mood`; unknown moods sound calm. */
  setMood(mood: string): void {
    if (mood === this.mood) return;
    this.mood = mood;
    if (this.context) this.play(mood);
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    this.level();
  }

  /** Lowers the sound while the narrator speaks, so the microphone hears the voice. */
  duck(ducked: boolean): void {
    this.ducked = ducked;
    this.level();
  }

  private level(): void {
    if (!this.context || !this.master) return;
    const target = this.muted ? 0 : LEVEL * (this.ducked ? DUCKED : 1);
    this.master.gain.setTargetAtTime(target, this.context.currentTime, 0.25);
  }

  private play(mood: string): void {
    const context = this.context!;
    const now = context.currentTime;
    const { notes, bright, air } = MOODS[mood] ?? MOODS.calm;

    const old = this.pad;
    if (old) {
      old.gain.gain.setTargetAtTime(0, now, FADE_S / 3);
      old.sources.forEach((source) => source.stop(now + 2 * FADE_S));
    }

    const gain = context.createGain();
    const filter = context.createBiquadFilter();
    gain.gain.value = 0;
    gain.gain.setTargetAtTime(1, now, FADE_S / 3);
    filter.frequency.value = bright;
    filter.connect(gain).connect(this.master!);

    const sources: AudioScheduledSourceNode[] = [];
    notes.forEach((note, i) => {
      // Two slightly detuned oscillators per note, each note breathing at its own slow pace.
      const voice = context.createGain();
      const breath = context.createOscillator();
      const depth = context.createGain();
      voice.gain.value = 0.5 / notes.length;
      breath.frequency.value = 0.05 + 0.027 * i;
      depth.gain.value = 0.3 / notes.length;
      breath.connect(depth).connect(voice.gain);
      voice.connect(filter);
      sources.push(breath);

      for (const [type, cents] of [["sine", -4], ["triangle", 5]] as const) {
        const tone = context.createOscillator();
        tone.type = type;
        tone.frequency.value = 440 * 2 ** ((note - 69) / 12);
        tone.detune.value = cents;
        tone.connect(voice);
        sources.push(tone);
      }
    });

    const noise = context.createBufferSource();
    const hiss = context.createBuffer(1, 2 * context.sampleRate, context.sampleRate);
    hiss.getChannelData(0).forEach((_, i, data) => (data[i] = Math.random() * 2 - 1));
    const band = context.createBiquadFilter();
    const breeze = context.createGain();
    noise.buffer = hiss;
    noise.loop = true;
    band.type = "bandpass";
    band.frequency.value = bright * 1.5;
    band.Q.value = 0.5;
    breeze.gain.value = air * 0.12;
    noise.connect(band).connect(breeze).connect(gain);
    sources.push(noise);

    sources.forEach((source) => source.start(now));
    this.pad = { gain, sources };
  }
}
