# Continue Autocomplete Configuration Guide

## Overview
This guide provides best practices and configuration options to optimize Continue's autocomplete performance. While Continue's autocomplete may feel slower than GitHub Copilot initially, proper configuration can significantly improve speed and quality.

## Performance Optimization Strategies

### 1. Model Selection

#### Fast Models (Recommended for Speed)
Choose lightweight models for faster autocomplete:

```json
{
  "tabAutocompleteModel": {
    "title": "Starcoder 1B",
    "provider": "ollama",
    "model": "starcoder:1b"
  }
}
```

**Recommended fast models:**
- `starcoder:1b` or `starcoder2:3b` (Ollama)
- `deepseek-coder:1.3b` (Ollama)
- `codestral` (Mistral API - very fast)
- `gpt-3.5-turbo` (OpenAI - good balance)

#### Quality vs Speed Trade-off
- **1B-3B models**: Fastest, good for basic completions
- **7B-13B models**: Slower but higher quality
- **API-based models**: Faster than local large models, but require internet

### 2. Configuration Parameters

Add these settings to your `config.json`:

```json
{
  "tabAutocompleteModel": {
    "title": "Fast Autocomplete",
    "provider": "ollama",
    "model": "starcoder:1b"
  },
  "tabAutocompleteOptions": {
    "maxPromptTokens": 1024,
    "debounceDelay": 350,
    "maxSuffixPercentage": 0.2,
    "disableInFiles": ["*.md", "*.txt"]
  }
}
```

#### Key Parameters Explained

| Parameter | Default | Recommended | Impact |
|-----------|---------|-------------|---------|
| `debounceDelay` | 350ms | 200-350ms | Lower = faster but more requests |
| `maxPromptTokens` | 1024 | 512-1024 | Lower = faster inference |
| `maxSuffixPercentage` | 0.25 | 0.1-0.2 | Lower = less context, faster |
| `multilineCompletions` | "auto" | "auto" or false | Disable for simple completions |

### 3. Provider-Specific Optimization

#### Ollama (Local)
Best for privacy and no API costs, but requires optimization:

```json
{
  "tabAutocompleteModel": {
    "title": "Starcoder",
    "provider": "ollama",
    "model": "starcoder:1b"
  }
}
```

**Performance tips:**
- Keep Ollama running (avoid cold starts)
- Use quantized models (Q4 or Q5)
- Ensure adequate RAM (8GB+ for 1B models)
- Use SSD for model storage
- Close other heavy applications

#### API Providers (Fastest)
For maximum speed, use API-based models:

**Mistral Codestral (Recommended):**
```json
{
  "tabAutocompleteModel": {
    "title": "Codestral",
    "provider": "mistral",
    "model": "codestral-latest",
    "apiKey": "your-api-key"
  }
}
```

**OpenAI:**
```json
{
  "tabAutocompleteModel": {
    "title": "GPT-3.5",
    "provider": "openai",
    "model": "gpt-3.5-turbo",
    "apiKey": "your-api-key"
  }
}
```

**Groq (Very Fast):**
```json
{
  "tabAutocompleteModel": {
    "title": "Groq Llama",
    "provider": "groq",
    "model": "llama3-70b-8192",
    "apiKey": "your-api-key"
  }
}
```

### 4. System-Level Optimization

#### Hardware Requirements
- **CPU**: Multi-core processor (6+ cores recommended for local models)
- **RAM**: 16GB+ for running 3B+ models locally
- **GPU**: CUDA-compatible GPU significantly speeds up local inference
- **Storage**: SSD recommended for model loading

#### Ollama GPU Acceleration
If using Ollama with NVIDIA GPU:
```bash
# Verify GPU is being used
ollama ps

# Set environment variable for GPU memory
export OLLAMA_GPU_LAYERS=35
```

### 5. VS Code Settings

Optimize VS Code itself for better performance:

```json
{
  "editor.quickSuggestions": {
    "other": true,
    "comments": false,
    "strings": false
  },
  "editor.suggestOnTriggerCharacters": true,
  "editor.acceptSuggestionOnCommitCharacter": true,
  "editor.snippetSuggestions": "bottom",
  "editor.suggest.preview": true
}
```

### 6. Network Optimization (API Providers)

For API-based completions:
- Use a stable, fast internet connection
- Consider regional API endpoints
- Monitor API rate limits
- Use caching when available

### 7. Selective Autocomplete

Disable autocomplete in files where it's not needed:

```json
{
  "tabAutocompleteOptions": {
    "disableInFiles": [
      "*.md",
      "*.txt",
      "*.log",
      "*.json",
      "*.yml",
      "*.yaml"
    ]
  }
}
```

## Recommended Configurations

### Configuration A: Maximum Speed (API-based)
```json
{
  "tabAutocompleteModel": {
    "title": "Codestral",
    "provider": "mistral",
    "model": "codestral-latest",
    "apiKey": "your-api-key"
  },
  "tabAutocompleteOptions": {
    "debounceDelay": 200,
    "maxPromptTokens": 512,
    "maxSuffixPercentage": 0.15
  }
}
```

### Configuration B: Balanced (Small Local Model)
```json
{
  "tabAutocompleteModel": {
    "title": "Starcoder 1B",
    "provider": "ollama",
    "model": "starcoder:1b"
  },
  "tabAutocompleteOptions": {
    "debounceDelay": 300,
    "maxPromptTokens": 768,
    "maxSuffixPercentage": 0.2
  }
}
```

### Configuration C: Quality-Focused (Larger Model, Slower)
```json
{
  "tabAutocompleteModel": {
    "title": "Deepseek Coder",
    "provider": "ollama",
    "model": "deepseek-coder:6.7b"
  },
  "tabAutocompleteOptions": {
    "debounceDelay": 400,
    "maxPromptTokens": 1024,
    "maxSuffixPercentage": 0.25,
    "multilineCompletions": "auto"
  }
}
```

## Troubleshooting

### Autocomplete is Still Slow

1. **Check model size**: Switch to smaller model (1B-3B parameters)
2. **Verify Ollama is running**: `ollama ps`
3. **Check system resources**: Close unnecessary applications
4. **Try API provider**: Consider Codestral or GPT-3.5 for speed
5. **Reduce context**: Lower `maxPromptTokens` to 512
6. **Increase debounce**: Set `debounceDelay` to 400-500ms

### Completions are Low Quality

1. **Use larger model**: Switch to 6.7B+ model
2. **Increase context**: Set `maxPromptTokens` to 1500-2000
3. **Enable multiline**: Set `multilineCompletions` to `"always"`
4. **Try specialized models**: Use `deepseek-coder` or `codestral`

### High CPU/Memory Usage

1. **Use smaller model**: Switch to 1B model
2. **Use API provider**: Offload computation to cloud
3. **Limit context**: Reduce `maxPromptTokens`
4. **Disable in large files**: Add file patterns to `disableInFiles`

## Comparison with GitHub Copilot

### Why Copilot Feels Faster

1. **Optimized infrastructure**: GitHub's dedicated servers
2. **Cached completions**: Copilot uses aggressive caching
3. **Smaller, faster models**: Copilot uses optimized model versions
4. **Network optimization**: CDN and edge computing

### Making Continue Competitive

- Use **Codestral** or **Groq** for API-based speed matching Copilot
- Use **Starcoder 1B** locally for fast, offline completions
- Optimize `debounceDelay` to 200-250ms
- Keep models warm (pre-load Ollama)

## Benchmarking Your Setup

Test autocomplete latency:

1. **Measure time to first completion**: Should be <500ms
2. **Check completion frequency**: Should appear within 2-3 keystrokes
3. **Monitor system resources**: CPU should stay below 50% during completions
4. **Test different file sizes**: Performance should be consistent

## Additional Resources

- [Continue Documentation](https://continue.dev/docs)
- [Ollama Model Library](https://ollama.ai/library)
- [Mistral Codestral](https://mistral.ai/news/codestral/)
- [Continue Discord Community](https://discord.gg/continue-dev)

## Summary

**For maximum speed comparable to Copilot:**
1. Use API providers (Codestral, Groq, or GPT-3.5)
2. Set `debounceDelay` to 200-250ms
3. Use `maxPromptTokens` of 512-768
4. Keep models small (1B-3B) if using local inference

**For best balance:**
1. Use Ollama with `starcoder:1b` or `deepseek-coder:1.3b`
2. Ensure GPU acceleration is enabled
3. Keep Ollama running to avoid cold starts
4. Disable autocomplete in non-code files

The key is finding the right balance between speed, quality, and resource usage for your specific workflow and hardware capabilities.
