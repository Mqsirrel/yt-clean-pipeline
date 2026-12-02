export const SENSITIVE_KEY_RE =
  /^(?:file(?:name)?|.*filename.*|title|.*token.*|.*auth.*|.*secret.*|.*url.*|.*access.?key.*|.*pair.*)$/i;

export function redactSecrets(raw: string, maxLen = 240, trim = false): string {
  const redacted = raw
    .replace(/\bhf_[A-Za-z0-9_-]+/g, "hf_[REDACTED]")
    .replace(/\bBearer\s+[A-Za-z0-9._-]+/gi, "Bearer [REDACTED]")
    .replace(/(x-session-token\s*[:=]\s*)[^\s,;]+/gi, "$1[REDACTED]")
    .replace(/([?&#](?:token|access_key|auth|key|pairId|pair_code)=)[^&\s#]+/gi, "$1[REDACTED]")
    .replace(/([?&]colab=)[^&\s#]+/gi, "$1[REDACTED]");
  return (trim ? redacted.trim() : redacted).slice(0, maxLen);
}
