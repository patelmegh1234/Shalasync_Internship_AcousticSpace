export async function validateAudioMagicBytesClient(
  file: File
): Promise<{ valid: boolean; format?: string; error?: string }> {
  const MAX_BYTES = 25 * 1024 * 1024;
  if (file.size === 0) {
    return { valid: false, error: "File is empty (0 bytes)." };
  }
  if (file.size > MAX_BYTES) {
    return { valid: false, error: "File exceeds 25 MB maximum upload guard." };
  }

  const slice = await file.slice(0, 16).arrayBuffer();
  const bytes = new Uint8Array(slice);
  if (bytes.length < 12) {
    return { valid: false, error: "File header too short for valid audio container." };
  }

  const ascii = (start: number, len: number) =>
    String.fromCharCode(...bytes.slice(start, start + len));

  if (ascii(0, 4) === "RIFF" && ascii(8, 4) === "WAVE") {
    return { valid: true, format: "wav" };
  }
  if (ascii(0, 3) === "ID3" || (bytes[0] === 0xff && (bytes[1] & 0xe0) === 0xe0)) {
    return { valid: true, format: "mp3" };
  }
  if (ascii(0, 4) === "fLaC") {
    return { valid: true, format: "flac" };
  }
  if (ascii(0, 4) === "OggS") {
    return { valid: true, format: "ogg" };
  }

  return {
    valid: false,
    error: "Client magic-byte guard rejected file: expected WAV, MP3, FLAC, or OGG binary signature.",
  };
}
