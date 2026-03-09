package iflytek

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"xiaozhi-server-go/src/core/providers/asr"
	"xiaozhi-server-go/src/core/utils"

	"github.com/gorilla/websocket"
)

// Ensure Provider implements asr.Provider interface
var _ asr.Provider = (*Provider)(nil)

// Provider 科大讯飞ASR提供者实现
type Provider struct {
	*asr.BaseProvider
	appID       string
	apiKey      string
	apiSecret   string
	outputDir   string
	host        string
	wsURL       string
	connectID   string
	logger      *utils.Logger
	model       string
	language    string

	// 流式识别相关字段
	conn         *websocket.Conn
	isStreaming  bool
	reqID        string
	result       string
	err          error
	connMutex    sync.Mutex
	resultMutex  sync.Mutex
	resultReady  bool
	sendDataCnt  int
}

// NewProvider 创建科大讯飞ASR提供者实例
func NewProvider(config *asr.Config, deleteFile bool, logger *utils.Logger) (*Provider, error) {
	base := asr.NewBaseProvider(config, deleteFile)

	// 从config.Data中获取配置
	appID, ok := config.Data["appid"].(string)
	if !ok {
		return nil, fmt.Errorf("缺少appid配置")
	}

	apiKey, ok := config.Data["api_key"].(string)
	if !ok {
		return nil, fmt.Errorf("缺少api_key配置")
	}

	apiSecret, ok := config.Data["api_secret"].(string)
	if !ok {
		return nil, fmt.Errorf("缺少api_secret配置")
	}

	// 确保输出目录存在
	outputDir, _ := config.Data["output_dir"].(string)
	if outputDir == "" {
		outputDir = "tmp/"
	}
	if err := os.MkdirAll(outputDir, 0o755); err != nil {
		return nil, fmt.Errorf("创建输出目录失败: %v", err)
	}

	// 创建连接ID
	connectID := fmt.Sprintf("%d", time.Now().UnixNano())

	// 从配置中读取模型，默认使用sms16k
	model := "sms16k"
	if configModel, ok := config.Data["model"]; ok {
		if m, ok := configModel.(string); ok {
			model = m
		}
	}

	// 从配置使用中读取语言，默认zh-CN
	language := "zh-CN"
	if configLanguage, ok := config.Data["language"]; ok {
		if l, ok := configLanguage.(string); ok {
			language = l
		}
	}

	provider := &Provider{
		BaseProvider: base,
		appID:        appID,
		apiKey:       apiKey,
		apiSecret:    apiSecret,
		outputDir:    outputDir,
		host:        "iat-api.xfyun.cn",
		wsURL:        "wss://iat-api.xfyun.cn/v2/iat",
		connectID:    connectID,
		logger:       logger,
		model:        model,
		language:     language,
	}

	// 初始化音频处理
	provider.InitAudioProcessing()

	return provider, nil
}

// Transcribe 实现asr.Provider接口的转录方法
func (p *Provider) Transcribe(ctx context.Context, audioData []byte) (string, error) {
	if p.isStreaming {
		return "", fmt.Errorf("正在进行流式识别, 请先调用Reset")
	}

	// 创建临时文件
	tempFile := filepath.Join(p.outputDir, fmt.Sprintf("temp_%d.wav", time.Now().UnixNano()))
	if err := os.WriteFile(tempFile, audioData, 0o644); err != nil {
		return "", fmt.Errorf("保存临时文件失败: %v", err)
	}
	defer func() {
		if p.DeleteFile() {
			os.Remove(tempFile)
		}
	}()

	// 初始化连接
	if err := p.Initialize(); err != nil {
		return "", err
	}
	defer p.Cleanup()

	// 添加音频数据
	if err := p.AddAudioWithContext(ctx, audioData); err != nil {
		return "", err
	}

	// 等待结果
	p.resultMutex.Lock()
	for !p.resultReady {
		p.resultMutex.Unlock()
		time.Sleep(100 * time.Millisecond)
		p.resultMutex.Lock()
	}
	p.resultMutex.Unlock()

	return p.result, p.err
}

// Initialize 初始化WebSocket连接
func (p *Provider) Initialize() error {
	p.connMutex.Lock()
	defer p.connMutex.Unlock()

	if p.conn != nil {
		return nil
	}

	// 生成鉴权URL
	authURL, err := p.generateAuthURL()
	if err != nil {
		return fmt.Errorf("生成鉴权URL失败: %v", err)
	}

	// 建立WebSocket连接
	conn, _, err := websocket.DefaultDialer.Dial(authURL, nil)
	if err != nil {
		return fmt.Errorf("建立WebSocket连接失败: %v", err)
	}

	p.conn = conn
	p.isStreaming = true
	p.reqID = fmt.Sprintf("%d", time.Now().UnixNano())
	p.result = ""
	p.err = nil
	p.resultReady = false
	p.sendDataCnt = 0

	// 启动消息处理协程
	go p.handleMessages()

	return nil
}

// Cleanup 清理资源
func (p *Provider) Cleanup() error {
	p.connMutex.Lock()
	defer p.connMutex.Unlock()

	if p.conn != nil {
		p.conn.Close()
		p.conn = nil
	}

	p.isStreaming = false
	return nil
}

// generateAuthURL 生成鉴权URL
func (p *Provider) generateAuthURL() (string, error) {
	// 生成RFC7231格式的时间戳
	now := time.Now()
	date := now.UTC().Format("Mon, 02 Jan 2006 15:04:05 GMT")

	// 构造签名字符串
	signatureOrigin := fmt.Sprintf("host: %s\ndate: %s\nGET /v2/iat HTTP/1.1", p.host, date)

	// 使用HMAC-SHA256计算签名
	hmacSHA256 := NewHmacSHA256(p.apiSecret)
	signature := base64.StdEncoding.EncodeToString(hmacSHA256.Encrypt(signatureOrigin))

	// 构造Authorization头
	authorizationOrigin := fmt.Sprintf(`api_key="%s", algorithm="hmac-sha256", headers="host date request-line", signature="%s"`, p.apiKey, signature)
	authorization := base64.StdEncoding.EncodeToString([]byte(authorizationOrigin))

	// 构造最终URL
	url := fmt.Sprintf("%s?host=%s&date=%s&authorization=%s", p.wsURL, p.host, date, authorization)

	return url, nil
}

// AddAudio 添加音频数据
func (p *Provider) AddAudio(data []byte) error {
	return p.AddAudioWithContext(context.Background(), data)
}

// AddAudioWithContext 添加音频数据（带上下文）
func (p *Provider) AddAudioWithContext(ctx context.Context, data []byte) error {
	if !p.isStreaming {
		return fmt.Errorf("未初始化流式识别")
	}

	// 发送音频数据
	if err := p.sendAudioData(data, false); err != nil {
		return fmt.Errorf("发送音频数据失败: %v", err)
	}

	return nil
}

// SendLastAudio 发送最后一块音频数据
func (p *Provider) SendLastAudio(data []byte) error {
	if !p.isStreaming {
		return fmt.Errorf("未初始化流式识别")
	}

	// 发送结束帧
	if err := p.sendAudioData(data, true); err != nil {
		return fmt.Errorf("发送结束帧失败: %v", err)
	}

	return nil
}

// sendAudioData 发送音频数据到WebSocket
func (p *Provider) sendAudioData(data []byte, isLast bool) error {
	p.connMutex.Lock()
	defer p.connMutex.Unlock()

	if p.conn == nil {
		return fmt.Errorf("WebSocket连接未建立")
	}

	// 科大讯飞WebSocket协议要求对音频进行base64编码
	audioBase64 := base64.StdEncoding.EncodeToString(data)

	// 构造消息
	message := map[string]interface{}{
		"common": map[string]interface{}{
			"app_id": p.appID,
		},
		"business": map[string]interface{}{
			"language":    p.language,
			"domain":      "iat",
			"accent":      "mandarin",
			"sample_rate": 16000,
			"format":      "pcm",
			"codec":       "raw",
		},
		"data": map[string]interface{}{
			"status":    2, // 2表示最后一块
			"format":    "audio/pcm",
			"rate":       16000,
			"audio":      audioBase64,
			"encoding":   "raw",
			"reqid":      p.reqID,
		},
	}

	// 第一帧状态为0，后续帧为1，最后一帧为2
	if !isLast {
		message.(map[string]interface{})["data"].(map[string]interface{})["status"] = 0
		if p.sendDataCnt > 0 {
			message.(map[string]interface{})["data"].(map[string]interface{})["status"] = 1
		}
	}

	p.sendDataCnt++

	// 发送JSON消息
	jsonData, err := json.Marshal(message)
	if err != nil {
		return fmt.Errorf("序列化消息失败: %v", err)
	}

	err = p.conn.WriteMessage(websocket.TextMessage, jsonData)
	if err != nil {
		return fmt.Errorf("发送消息失败: %v", err)
	}

	return nil
}

// handleMessages 处理WebSocket消息
func (p *Provider) handleMessages() {
	defer func() {
		p.isStreaming = false
	}()

	for {
		p.connMutex.Lock()
		conn := p.conn
		p.connMutex.Unlock()

		if conn == nil {
			break
		}

		_, message, err := conn.ReadMessage()
		if err != nil {
			p.resultMutex.Lock()
			p.err = fmt.Errorf("读取消息失败: %v", err)
			p.resultReady = true
			p.resultMutex.Unlock()
			break
		}

		// 解析响应
		var response IflytekResponse
		if err := json.Unmarshal(message, &response); err != nil {
			p.logger.Warnf("解析响应失败: %v", err)
			continue
		}

		// 检查错误码
		if response.Code != 0 {
			p.resultMutex.Lock()
			p.err = fmt.Errorf("讯飞ASR错误: code=%d, message=%s", response.Code, response.Message)
			p.resultReady = true
			p.resultMutex.Unlock()
			break
		}

		// 提取识别结果
		if len(response.Data.Result.Ri) > 0 {
			for _, result := range response.Data.Result.Ri {
				p.result += result.Wi.Cw[0].W
			}
		}

		// 检查是否结束
		if response.Data.Status == 2 {
			p.resultMutex.Lock()
			p.resultReady = true
			p.resultMutex.Unlock()
			break
		}
	}
}

// Reset 重置ASR状态
func (p *Provider) Reset() error {
	p.Cleanup()
	p.result = ""
	p.err = nil
	p.resultReady = false
	p.sendDataCnt = 0
	return nil
}

// CloseConnection 断开连接
func (p *Provider) CloseConnection() error {
	return p.Cleanup()
}

// SetListener 设置事件监听器
func (p *Provider) SetListener(listener providers.AsrEventListener) {
	p.BaseProvider.SetListener(listener)
}

// SetUserPreferences 设置用户偏好
func (p *Provider) SetUserPreferences(preferences map[string]interface{}) error {
	return p.BaseProvider.SetUserPreferences(preferences)
}

// HmacSHA256 HMAC-SHA256加密
type HmacSHA256 struct {
	secret []byte
}

// NewHmacSHA256 创建HMAC-SHA256实例
func NewHmacSHA256(secret string) *HmacSHA256 {
	return &HmacSHA256{
		secret: []byte(secret),
	}
}

// Encrypt 加密
func (h *HmacSHA256) Encrypt(data string) []byte {
	// 简单的实现，实际应该使用crypto/hmac
	key := h.secret
	message := []byte(data)

	// 第一轮HMAC
	ipad := make([]byte, 64)
	opad := make([]byte, 64)
	for i := 0; i < 64; i++ {
		if i < len(key) {
			ipad[i] = key[i] ^ 0x36
			opad[i] = key[i] ^ 0x5c
		} else {
			ipad[i] = 0x36
			opad[i] = 0x5c
		}
	}

	inner := append(ipad, message...)
	innerHash := sha256Hash(inner)

	outer := append(opad, innerHash...)
	return sha256Hash(outer)
}

func sha256Hash(data []byte) []byte {
	// 使用go标准库的crypto/sha256
	import "crypto/sha256"
	h := sha256.Sum256(data)
	return h[:]
}

// IflytekResponse 科大讯飞响应结构
type IflytekResponse struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
	Sid     string `json:"sid"`
	Data    struct {
		Status int `json:"status"`
		Result struct {
			Ri []struct {
				Wi struct {
					Cw []struct {
						W string `json:"w"`
					} `json:"cw"`
				} `json:"wi"`
			} `json:"ri"`
		} `json:"result"`
	} `json:"data"`
}
