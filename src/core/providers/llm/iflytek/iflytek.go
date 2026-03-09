package iflytek

import (
	"bufio"
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
	"xiaozhi-server-go/src/core/providers/llm"
	"xiaozhi-server-go/src/core/types"

	"github.com/sashabaranov/go-openai"
)

// Provider 科大讯飞星火大模型LLM提供者
type Provider struct {
	*llm.BaseProvider
	client      *http.Client
	apiKey      string
	apiSecret   string
	appID       string
	baseURL     string
	maxTokens   int
	requestPath string // 请求路径，如 /v3.5/chat
}

// iflytekRequest 请求结构体
type iflytekRequest struct {
	Model     string                   `json:"model"`
	Messages  []map[string]interface{} `json:"messages"`
	Stream    bool                     `json:"stream"`
	MaxTokens int                      `json:"max_tokens,omitempty"`
	Temperature float64                `json:"temperature,omitempty"`
	TopP      float64                  `json:"top_p,omitempty"`
	Tools     []openai.Tool            `json:"tools,omitempty"`
}

// iflytekStreamResponse SSE响应结构
type iflytekStreamResponse struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	Model   string `json:"model"`
	Choices []struct {
		Index int `json:"index"`
		Delta struct {
			Role      string           `json:"role,omitempty"`
			Content   string           `json:"content,omitempty"`
			ToolCalls []openai.ToolCall `json:"tool_calls,omitempty"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason,omitempty"`
	} `json:"choices"`
	Usage struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		TotalTokens      int `json:"total_tokens"`
	} `json:"usage"`
}

// iflytekError 错误响应结构
type iflytekError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// 注册提供者
func init() {
	llm.Register("iflytek", NewProvider)
}

// NewProvider 创建Iflytek提供者
func NewProvider(config *llm.Config) (llm.Provider, error) {
	base := llm.NewBaseProvider(config)
	provider := &Provider{
		BaseProvider: base,
		maxTokens:    config.MaxTokens,
	}

	if provider.maxTokens <= 0 {
		provider.maxTokens = 2048
	}

	// 从Extra字段读取app_id和api_secret配置
	if config.Extra != nil {
		if appID, ok := config.Extra["app_id"].(string); ok {
			provider.appID = appID
		}
		if apiSecret, ok := config.Extra["api_secret"].(string); ok {
			provider.apiSecret = apiSecret
		}
	}

	return provider, nil
}

// Initialize 初始化提供者
func (p *Provider) Initialize() error {
	config := p.Config()
	if config.APIKey == "" {
		return fmt.Errorf("missing Iflytek API key")
	}
	if p.appID == "" {
		return fmt.Errorf("missing Iflytek APP ID")
	}

	p.apiKey = config.APIKey
	p.client = &http.Client{
		Timeout: 120 * time.Second,
	}

	// 根据模型名称确定基础URL
	// V1.5: generalv1.5 -> https://spark-api.xf-yun.com/v1.5/chat
	// V2.0: generalv2 -> https://spark-api.xf-yun.com/v2.0/chat
	// V3.0: generalv3 -> https://spark-api.xf-yun.com/v3.0/chat
	// V3.5: generalv3.5 -> https://spark-api.xf-yun.com/v3.5/chat
	modelName := config.ModelName
	if config.BaseURL != "" {
		p.baseURL = config.BaseURL
	} else {
		// 根据模型名称推断版本
		if strings.Contains(modelName, "v3.5") || strings.Contains(modelName, "3.5") {
			p.baseURL = "https://spark-api.xf-yun.com/v3.5/chat"
		} else if strings.Contains(modelName, "v3") || strings.Contains(modelName, "3.0") {
			p.baseURL = "https://spark-api.xf-yun.com/v3.0/chat"
		} else if strings.Contains(modelName, "v2") || strings.Contains(modelName, "2.0") {
			p.baseURL = "https://spark-api.xf-yun.com/v2.0/chat"
		} else {
			// 默认使用V1.5
			p.baseURL = "https://spark-api.xf-yun.com/v1.5/chat"
		}
	}

	return nil
}

// Cleanup 清理资源
func (p *Provider) Cleanup() error {
	return nil
}

// buildAuthHeader 构建鉴权header
func (p *Provider) buildAuthHeader() (string, error) {
	// 鉴权参数
	host := "spark-api.xf-yun.com"
	now := time.Now().UTC()
	date := now.Format(http.TimeFormat)

	// 构建签名字符串
	signatureOrigin := fmt.Sprintf("host: %s\ndate: %s\nGET /v3.5/chat HTTP/1.1", host, date)

	// 使用API Key进行HMAC-SHA256签名
	h := hmac.New(sha256.New, []byte(p.apiKey))
	h.Write([]byte(signatureOrigin))
	signature := base64.StdEncoding.EncodeToString(h.Sum(nil))

	// 构建Authorization
	authHeader := fmt.Sprintf(`hmac username="%s", algorithm="hmac-sha256", headers="host date request-line", signature="%s"`,
		p.appID, signature)

	return authHeader, nil
}

// Response types.LLMProvider接口实现
func (p *Provider) Response(ctx context.Context, sessionID string, messages []types.Message) (<-chan string, error) {
	responseChan := make(chan string, 10)

	go func() {
		defer close(responseChan)

		// 转换消息格式
		reqMessages := make([]map[string]interface{}, len(messages))
		for i, msg := range messages {
			reqMessages[i] = map[string]interface{}{
				"role":    msg.Role,
				"content": msg.Content,
			}
		}

		// 构建请求
		reqBody := iflytekRequest{
			Model:     p.Config().ModelName,
			Messages:  reqMessages,
			Stream:    true,
			MaxTokens: p.maxTokens,
		}

		// 添加可选参数
		if p.Config().Temperature > 0 {
			reqBody.Temperature = p.Config().Temperature
		}
		if p.Config().TopP > 0 {
			reqBody.TopP = p.Config().TopP
		}

		// 序列化请求
		jsonData, err := json.Marshal(reqBody)
		if err != nil {
			responseChan <- fmt.Sprintf("【请求序列化失败: %v】", err)
			return
		}

		// 创建HTTP请求
		req, err := http.NewRequestWithContext(ctx, "POST", p.baseURL, bytes.NewBuffer(jsonData))
		if err != nil {
			responseChan <- fmt.Sprintf("【创建请求失败: %v】", err)
			return
		}

		// 设置header
		req.Header.Set("Content-Type", "application/json")

		// 构建鉴权header
		authHeader, err := p.buildAuthHeader()
		if err != nil {
			responseChan <- fmt.Sprintf("【构建鉴权失败: %v】", err)
			return
		}
		req.Header.Set("Authorization", authHeader)

		// 添加日期header
		now := time.Now().UTC()
		req.Header.Set("Date", now.Format(http.TimeFormat))
		req.Header.Set("Host", "spark-api.xf-yun.com")

		// 发送请求
		resp, err := p.client.Do(req)
		if err != nil {
			responseChan <- fmt.Sprintf("【Iflytek服务响应异常: %v】", err)
			return
		}
		defer resp.Body.Close()

		// 检查响应状态
		if resp.StatusCode != http.StatusOK {
			body, _ := io.ReadAll(resp.Body)
			// 尝试解析错误信息
			var errResp iflytekError
			if json.Unmarshal(body, &errResp) == nil && errResp.Message != "" {
				responseChan <- fmt.Sprintf("【Iflytek服务错误 %d: %s】", resp.StatusCode, errResp.Message)
			} else {
				responseChan <- fmt.Sprintf("【Iflytek服务错误 %d: %s】", resp.StatusCode, string(body))
			}
			return
		}

		// 读取SSE流
		reader := bufio.NewReader(resp.Body)
		for {
			line, err := reader.ReadBytes('\n')
			if err != nil {
				if err != io.EOF {
					responseChan <- fmt.Sprintf("【读取响应失败: %v】", err)
				}
				break
			}

			line = bytes.TrimSpace(line)
			if len(line) == 0 {
				continue
			}

			// SSE格式: "data: {...}"
			if bytes.HasPrefix(line, []byte("data: ")) {
				data := bytes.TrimPrefix(line, []byte("data: "))

				// 检查是否是结束标记
				if string(data) == "[DONE]" {
					break
				}

				// 解析JSON
				var streamResp iflytekStreamResponse
				if err := json.Unmarshal(data, &streamResp); err != nil {
					continue
				}

				// 提取内容
				if len(streamResp.Choices) > 0 {
					content := streamResp.Choices[0].Delta.Content
					if content != "" {
						responseChan <- content
					}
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

		// 转换消息格式
		reqMessages := make([]map[string]interface{}, len(messages))
		for i, msg := range messages {
			msgMap := map[string]interface{}{
				"role":    msg.Role,
				"content": msg.Content,
			}

			// 处理tool_call_id字段（tool消息必需）
			if msg.ToolCallID != "" {
				msgMap["tool_call_id"] = msg.ToolCallID
			}

			// 处理tool_calls字段（assistant消息中的工具调用）
			if len(msg.ToolCalls) > 0 {
				toolCalls := make([]map[string]interface{}, len(msg.ToolCalls))
				for j, tc := range msg.ToolCalls {
					toolCalls[j] = map[string]interface{}{
						"id":   tc.ID,
						"type": tc.Type,
						"function": map[string]interface{}{
							"name":      tc.Function.Name,
							"arguments": tc.Function.Arguments,
						},
					}
				}
				msgMap["tool_calls"] = toolCalls
			}

			reqMessages[i] = msgMap
		}

		// 构建请求
		reqBody := iflytekRequest{
			Model:    p.Config().ModelName,
			Messages: reqMessages,
			Tools:    tools,
			Stream:   true,
		}

		// 添加可选参数
		if p.Config().Temperature > 0 {
			reqBody.Temperature = p.Config().Temperature
		}
		if p.Config().TopP > 0 {
			reqBody.TopP = p.Config().TopP
		}

		// 序列化请求
		jsonData, err := json.Marshal(reqBody)
		if err != nil {
			responseChan <- types.Response{
				Content: fmt.Sprintf("【请求序列化失败: %v】", err),
				Error:   err.Error(),
			}
			return
		}

		// 创建HTTP请求
		req, err := http.NewRequestWithContext(ctx, "POST", p.baseURL, bytes.NewBuffer(jsonData))
		if err != nil {
			responseChan <- types.Response{
				Content: fmt.Sprintf("【创建请求失败: %v】", err),
				Error:   err.Error(),
			}
			return
		}

		// 设置header
		req.Header.Set("Content-Type", "application/json")

		// 构建鉴权header
		authHeader, err := p.buildAuthHeader()
		if err != nil {
			responseChan <- types.Response{
				Content: fmt.Sprintf("【构建鉴权失败: %v】", err),
				Error:   err.Error(),
			}
			return
		}
		req.Header.Set("Authorization", authHeader)

		// 添加日期header
		now := time.Now().UTC()
		req.Header.Set("Date", now.Format(http.TimeFormat))
		req.Header.Set("Host", "spark-api.xf-yun.com")

		// 发送请求
		resp, err := p.client.Do(req)
		if err != nil {
			responseChan <- types.Response{
				Content: fmt.Sprintf("【Iflytek服务响应异常: %v】", err),
				Error:   err.Error(),
			}
			return
		}
		defer resp.Body.Close()

		// 检查响应状态
		if resp.StatusCode != http.StatusOK {
			body, _ := io.ReadAll(resp.Body)
			// 尝试解析错误信息
			var errResp iflytekError
			if json.Unmarshal(body, &errResp) == nil && errResp.Message != "" {
				responseChan <- types.Response{
					Content: fmt.Sprintf("【Iflytek服务错误 %d: %s】", resp.StatusCode, errResp.Message),
					Error:   fmt.Sprintf("HTTP %d: %s", resp.StatusCode, errResp.Message),
				}
			} else {
				responseChan <- types.Response{
					Content: fmt.Sprintf("【Iflytek服务错误 %d: %s】", resp.StatusCode, string(body)),
					Error:   fmt.Sprintf("HTTP %d", resp.StatusCode),
				}
			}
			return
		}

		// 读取SSE流
		reader := bufio.NewReader(resp.Body)
		for {
			line, err := reader.ReadBytes('\n')
			if err != nil {
				if err != io.EOF {
					responseChan <- types.Response{
						Content: fmt.Sprintf("【读取响应失败: %v】", err),
						Error:   err.Error(),
					}
				}
				break
			}

			line = bytes.TrimSpace(line)
			if len(line) == 0 {
				continue
			}

			// SSE格式: "data: {...}"
			if bytes.HasPrefix(line, []byte("data: ")) {
				data := bytes.TrimPrefix(line, []byte("data: "))

				// 检查是否是结束标记
				if string(data) == "[DONE]" {
					break
				}

				// 解析JSON
				var streamResp iflytekStreamResponse
				if err := json.Unmarshal(data, &streamResp); err != nil {
					continue
				}

				// 提取内容和工具调用
				if len(streamResp.Choices) > 0 {
					delta := streamResp.Choices[0].Delta

					// 处理工具调用
					if len(delta.ToolCalls) > 0 {
						toolCalls := make([]types.ToolCall, len(delta.ToolCalls))
						for i, tc := range delta.ToolCalls {
							toolCalls[i] = types.ToolCall{
								ID:   tc.ID,
								Type: string(tc.Type),
								Function: types.FunctionCall{
									Name:      tc.Function.Name,
									Arguments: tc.Function.Arguments,
								},
							}
						}
						responseChan <- types.Response{
							ToolCalls: toolCalls,
						}
						continue
					}

					// 处理文本内容
					if delta.Content != "" {
						responseChan <- types.Response{
							Content: delta.Content,
						}
					}
				}
			}
		}
	}()

	return responseChan, nil
}
