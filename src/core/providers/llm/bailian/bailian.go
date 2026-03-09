package bailian

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"xiaozhi-server-go/src/core/providers/llm"
	"xiaozhi-server-go/src/core/types"

	"github.com/sashabaranov/go-openai"
)

// Provider 百联LLM提供者
type Provider struct {
	*llm.BaseProvider
	client  *http.Client
	baseURL string
}

// 注册提供者
func init() {
	llm.Register("bailian", NewProvider)
}

// NewProvider 创建百联提供者
func NewProvider(config *llm.Config) (llm.Provider, error) {
	base := llm.NewBaseProvider(config)
	provider := &Provider{
		BaseProvider: base,
		client:       &http.Client{},
	}
	return provider, nil
}

// Initialize 初始化提供者
func (p *Provider) Initialize() error {
	config := p.Config()
	if config.APIKey == "" {
		return fmt.Errorf("缺少百联API Key")
	}

	p.baseURL = config.BaseURL
	if p.baseURL == "" {
		// 阿里云百炼默认地址
		p.baseURL = "https://dashscope.aliyuncs.com/api/v1"
	}

	return nil
}

// Cleanup 清理资源
func (p *Provider) Cleanup() error {
	return nil
}

// Response types.LLMProvider接口实现
func (p *Provider) Response(ctx context.Context, sessionID string, messages []types.Message) (<-chan string, error) {
	responseChan := make(chan string, 10)

	go func() {
		defer close(responseChan)

		// 转换消息格式
		chatMessages := make([]map[string]interface{}, len(messages))
		for i, msg := range messages {
			chatMessages[i] = map[string]interface{}{
				"role":    msg.Role,
				"content": msg.Content,
			}
		}

		// 构建请求
		modelName := p.Config().ModelName
		if modelName == "" {
			modelName = "qwen-turbo"
		}

		reqBody := map[string]interface{}{
			"model":      modelName,
			"input": map[string]interface{}{
				"messages": chatMessages,
			},
			"parameters": map[string]interface{}{
				"stream": true,
			},
		}

		// 设置 max_tokens
		if p.Config().MaxTokens > 0 {
			reqBody["parameters"].(map[string]interface{})["max_tokens"] = p.Config().MaxTokens
		}

		// 设置 temperature
		if p.Config().Temperature > 0 {
			reqBody["parameters"].(map[string]interface{})["temperature"] = p.Config().Temperature
		}

		// 设置 top_p
		if p.Config().TopP > 0 {
			reqBody["parameters"].(map[string]interface{})["top_p"] = p.Config().TopP
		}

		reqBytes, err := json.Marshal(reqBody)
		if err != nil {
			responseChan <- fmt.Sprintf("【百联服务请求构建失败: %v】", err)
			return
		}

		// 调用阿里云百炼API
		url := p.baseURL + "/services/aigc/text-generation/generation"
		req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewBuffer(reqBytes))
		if err != nil {
			responseChan <- fmt.Sprintf("【百联服务请求创建失败: %v】", err)
			return
		}

		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+p.Config().APIKey)
		req.Header.Set("X-DashScope-Async", "disable") // 启用流式输出

		resp, err := p.client.Do(req)
		if err != nil {
			responseChan <- fmt.Sprintf("【百联服务响应异常: %v】", err)
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			body, _ := io.ReadAll(resp.Body)
			responseChan <- fmt.Sprintf("【百联服务响应错误: %s, %s】", resp.Status, string(body))
			return
		}

		// 处理流式响应
		decoder := json.NewDecoder(resp.Body)
		isActive := true

		for {
			var result map[string]interface{}
			if err := decoder.Decode(&result); err != nil {
				if err == io.EOF {
					break
				}
				break
			}

			// 检查是否是流式响应
			if choices, ok := result["choices"].([]interface{}); ok && len(choices) > 0 {
				if choice, ok := choices[0].(map[string]interface{}); ok {
					if delta, ok := choice["delta"].(map[string]interface{}); ok {
						if content, ok := delta["content"].(string); ok && content != "" {
							// 处理思考标签
							if content, isActive = handleThinkTags(content, isActive); content != "" {
								responseChan <- content
							}
						}
					}
				}
			}

			// 检查是否有错误
			if errMsg, ok := result["message"].(string); ok {
				if errMsg != "" {
					responseChan <- fmt.Sprintf("【百联服务错误: %s】", errMsg)
					return
				}
			}
		}
	}()

	return responseChan, nil
}

// ResponseWithFunctions types.LLMProvider接口实现
func (p *Provider) ResponseWithFunctions(ctx context.Context, sessionID string, messages []types.Message, tools []openai.Tool) (<-chan types.Response, error) {
	responseChan := make(chan types.Response, 10)

	go func() {
		defer close(responseChan)

		// 转换工具格式
		openaiTools := make([]map[string]interface{}, len(tools))
		for i, tool := range tools {
			openaiTools[i] = map[string]interface{}{
				"type": "function",
				"function": map[string]interface{}{
					"name":        tool.Function.Name,
					"description": tool.Function.Description,
					"parameters":  tool.Function.Parameters,
				},
			}
		}

		// 转换消息格式
		chatMessages := make([]map[string]interface{}, len(messages))
		for i, msg := range messages {
			msgMap := map[string]interface{}{
				"role":    msg.Role,
				"content": msg.Content,
			}

			// 处理tool_calls
			if len(msg.ToolCalls) > 0 {
				toolCalls := make([]map[string]interface{}, len(msg.ToolCalls))
				for j, tc := range msg.ToolCalls {
					toolCalls[j] = map[string]interface{}{
						"id": tc.ID,
						"type": "function",
						"function": map[string]interface{}{
							"name":      tc.Function.Name,
							"arguments": tc.Function.Arguments,
						},
					}
				}
				msgMap["tool_calls"] = toolCalls
			}

			// 处理tool_call_id
			if msg.ToolCallID != "" {
				msgMap["tool_call_id"] = msg.ToolCallID
			}

			chatMessages[i] = msgMap
		}

		// 构建请求
		modelName := p.Config().ModelName
		if modelName == "" {
			modelName = "qwen-turbo"
		}

		reqBody := map[string]interface{}{
			"model":      modelName,
			"input": map[string]interface{}{
				"messages": chatMessages,
			},
			"parameters": map[string]interface{}{
				"stream":   true,
				"tools":    openaiTools,
			},
		}

		// 设置 max_tokens
		if p.Config().MaxTokens > 0 {
			reqBody["parameters"].(map[string]interface{})["max_tokens"] = p.Config().MaxTokens
		}

		// 设置 temperature
		if p.Config().Temperature > 0 {
			reqBody["parameters"].(map[string]interface{})["temperature"] = p.Config().Temperature
		}

		reqBytes, err := json.Marshal(reqBody)
		if err != nil {
			responseChan <- types.Response{
				Content: fmt.Sprintf("【百联服务请求构建失败: %v】", err),
				Error:   err.Error(),
			}
			return
		}

		// 调用阿里云百炼API
		url := p.baseURL + "/services/aigc/text-generation/generation"
		req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewBuffer(reqBytes))
		if err != nil {
			responseChan <- types.Response{
				Content: fmt.Sprintf("【百联服务请求创建失败: %v】", err),
				Error:   err.Error(),
			}
			return
		}

		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+p.Config().APIKey)
		req.Header.Set("X-DashScope-Async", "disable")

		resp, err := p.client.Do(req)
		if err != nil {
			responseChan <- types.Response{
				Content: fmt.Sprintf("【百联服务响应异常: %v】", err),
				Error:   err.Error(),
			}
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			body, _ := io.ReadAll(resp.Body)
			responseChan <- types.Response{
				Content: fmt.Sprintf("【百联服务响应错误: %s, %s】", resp.Status, string(body)),
				Error:   resp.Status,
			}
			return
		}

		// 处理流式响应
		decoder := json.NewDecoder(resp.Body)

		for {
			var result map[string]interface{}
			if err := decoder.Decode(&result); err != nil {
				if err == io.EOF {
					break
				}
				break
			}

			response := types.Response{}

			// 检查输出
			if output, ok := result["output"].(map[string]interface{}); ok {
				if choices, ok := output["choices"].([]interface{}); ok && len(choices) > 0 {
					if choice, ok := choices[0].(map[string]interface{}); ok {
						if delta, ok := choice["delta"].(map[string]interface{}); ok {
							if content, ok := delta["content"].(string); ok {
								response.Content = content
							}
						}
						if finishReason, ok := choice["finish_reason"].(string); ok {
							response.StopReason = finishReason
						}
					}
				}
			}

			// 检查工具调用
			if toolCalls, ok := result["output"].(map[string]interface{}); ok {
				if tc, ok := toolCalls["tool_calls"].([]interface{}); ok && len(tc) > 0 {
					toolCallsResult := make([]types.ToolCall, len(tc))
					for i, tcItem := range tc {
						if tcMap, ok := tcItem.(map[string]interface{}); ok {
							functionMap, _ := tcMap["function"].(map[string]interface{})
							toolCallsResult[i] = types.ToolCall{
								ID: tcMap["id"].(string),
								Type: "function",
								Function: types.FunctionCall{
									Name:      functionMap["name"].(string),
									Arguments: functionMap["arguments"].(string),
								},
							}
						}
					}
					response.ToolCalls = toolCallsResult
				}
			}

			// 检查错误
			if errMsg, ok := result["message"].(string); ok {
				if errMsg != "" {
					response.Error = errMsg
				}
			}

			if response.Content != "" || len(response.ToolCalls) > 0 || response.Error != "" {
				responseChan <- response
			}
		}
	}()

	return responseChan, nil
}

// handleThinkTags 处理思考标签
func handleThinkTags(content string, isActive bool) (string, bool) {
	// 处理<reflect>思考标签
	if content == "<reflect>" {
		return "", false
	}
	if content == "</reflect>" {
		return "", true
	}

	if !isActive {
		return "", isActive
	}

	return content, isActive
}
