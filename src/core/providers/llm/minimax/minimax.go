package minimax

import (
	"context"
	"fmt"
	"xiaozhi-server-go/src/core/providers/llm"
	"xiaozhi-server-go/src/core/types"

	"github.com/sashabaranov/go-openai"
)

// Provider MiniMax LLM提供者
type Provider struct {
	*llm.BaseProvider
	client    *openai.Client
	maxTokens int
}

// 注册提供者
func init() {
	llm.Register("minimax", NewProvider)
}

// NewProvider 创建MiniMax提供者
func NewProvider(config *llm.Config) (llm.Provider, error) {
	base := llm.NewBaseProvider(config)
	provider := &Provider{
		BaseProvider: base,
		maxTokens:    config.MaxTokens,
	}
	if provider.maxTokens <= 0 {
		provider.maxTokens = 500
	}

	return provider, nil
}

// Initialize 初始化提供者
func (p *Provider) Initialize() error {
	config := p.Config()
	if config.APIKey == "" {
		return fmt.Errorf("missing MiniMax API key")
	}

	clientConfig := openai.DefaultConfig(config.APIKey)
	if config.BaseURL != "" {
		clientConfig.BaseURL = config.BaseURL
	} else {
		// MiniMax默认API地址
		clientConfig.BaseURL = "https://api.minimax.chat/v1"
	}

	p.client = openai.NewClientWithConfig(clientConfig)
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
		chatMessages := make([]openai.ChatCompletionMessage, len(messages))
		for i, msg := range messages {
			chatMessages[i] = openai.ChatCompletionMessage{
				Role:    msg.Role,
				Content: msg.Content,
			}
		}

		stream, err := p.client.CreateChatCompletionStream(
			ctx,
			openai.ChatCompletionRequest{
				Model:     p.Config().ModelName,
				Messages:  chatMessages,
				Stream:    true,
				MaxTokens: p.maxTokens,
			},
		)
		if err != nil {
			responseChan <- fmt.Sprintf("【MiniMax服务响应异常: %v】", err)
			return
		}
		defer stream.Close()

		isActive := true
		for {
			response, err := stream.Recv()
			if err != nil {
				break
			}

			if len(response.Choices) > 0 {
				content := response.Choices[0].Delta.Content
				if content != "" {
					// 处理思考标签
					content, isActive = p.processThoughtTag(content, isActive)
					if content != "" {
						responseChan <- content
					}
				}
			}
		}
	}()

	return responseChan, nil
}

// processThoughtTag 处理思考标签
func (p *Provider) processThoughtTag(content string, isActive bool) (string, bool) {
	if content == "<think>" {
		return "", false
	}
	if content == "</think>" {
		return "", true
	}

	if !isActive {
		return "", isActive
	}

	return content, isActive
}

// ResponseWithFunctions types.LLMProvider接口实现
func (p *Provider) ResponseWithFunctions(
	ctx context.Context,
	sessionID string,
	messages []types.Message,
	tools []openai.Tool,
) (<-chan types.Response, error) {
	responseChan := make(chan types.Response, 10)

	go func() {
		defer close(responseChan)

		// 转换消息格式
		chatMessages := make([]openai.ChatCompletionMessage, len(messages))
		for i, msg := range messages {
			chatMessages[i] = openai.ChatCompletionMessage{
				Role:    msg.Role,
				Content: msg.Content,
			}
		}

		stream, err := p.client.CreateChatCompletionStream(
			ctx,
			openai.ChatCompletionRequest{
				Model:     p.Config().ModelName,
				Messages:  chatMessages,
				Stream:    true,
				Tools:     tools,
				MaxTokens: p.maxTokens,
			},
		)
		if err != nil {
			responseChan <- types.Response{
				Content: fmt.Sprintf("【MiniMax服务响应异常: %v】", err),
				IsError:  true,
			}
			return
		}
		defer stream.Close()

		isActive := true
		for {
			response, err := stream.Recv()
			if err != nil {
				break
			}

			if len(response.Choices) > 0 {
				delta := response.Choices[0].Delta

				// 处理内容
				if delta.Content != "" {
					content, active := p.processThoughtTag(delta.Content, isActive)
					isActive = active
					if content != "" {
						responseChan <- types.Response{
							Content: content,
							IsError:  false,
						}
					}
				}

				// 处理函数调用
				if delta.ToolCalls != nil {
					for _, toolCall := range delta.ToolCalls {
						responseChan <- types.Response{
							Content:   "",
							IsError:    false,
							ToolCalls: []types.ToolCall{{
								ID:   toolCall.ID,
								Name: toolCall.Function.Name,
								Args: toolCall.Function.Arguments,
							}},
						}
					}
				}
			}
		}
	}()

	return responseChan, nil
}
