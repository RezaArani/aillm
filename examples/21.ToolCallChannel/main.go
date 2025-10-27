package main

import (
	"context"
	"fmt"
	"log"
	"os"

	aillm "github.com/RezaArani/aillm/controller"

	"github.com/tmc/langchaingo/llms"
)

func main() {
	// Initialize the LLM container
	llm := aillm.LLMContainer{
		SearchAlgorithm: aillm.NoSearch,
	}

	// Set up your LLM client (example with OpenAI)
	llm.LLMClient = &aillm.OpenAIController{
		Config: aillm.LLMConfig{
			Apiurl:   os.Getenv("APIURL"),
			AiModel:  os.Getenv("OPENAIMODEL"),
			APIToken: os.Getenv("APITOKEN"),
		},
	}

	// Initialize the container
	if err := llm.Init(); err != nil {
		log.Fatal(err)
	}

	// Create a channel to receive tool call steps
	toolCallChannel := make(chan aillm.ToolCallStep, 10)

	// Start a goroutine to monitor tool calls and LLM responses
	go func() {
		for step := range toolCallChannel {
			switch step.EventType {
			case "prompt":
				fmt.Printf("\n🟦 USER PROMPT (Iteration %d)\n", step.Iteration)
				fmt.Printf("Content: %s\n", step.Content)
				fmt.Printf("Timestamp: %s\n", step.Timestamp.Format("15:04:05.000"))
				fmt.Println("─────────────────────────────")

			case "llm_response":
				fmt.Printf("\n🟩 LLM RESPONSE (Iteration %d)\n", step.Iteration)
				fmt.Printf("Content: %s\n", step.Content)
				fmt.Printf("Timestamp: %s\n", step.Timestamp.Format("15:04:05.000"))
				fmt.Println("─────────────────────────────")

			case "tool_call":
				fmt.Printf("\n🟨 TOOL EXECUTION (Iteration %d)\n", step.Iteration)
				fmt.Printf("Tool: %s\n", step.ToolName)
				fmt.Printf("Arguments: %s\n", step.ToolArguments)
				fmt.Printf("Result: %s\n", step.ToolResult)
				fmt.Printf("Timestamp: %s\n", step.Timestamp.Format("15:04:05.000"))
				fmt.Println("─────────────────────────────")
			}
		}
	}()

	// Define tools
	tools := aillm.AillmTools{
		Handlers: map[string]func(interface{}) (string, error){
			"get_weather": func(args interface{}) (string, error) {
				// Mock weather function
				return `{"temperature": "22°C", "condition": "sunny"}`, nil
			},
			"get_time": func(args interface{}) (string, error) {
				// Mock time function
				return `{"time": "14:30", "timezone": "UTC"}`, nil
			},
		},
		Tools: []llms.Tool{
			{
				Type: "function",
				Function: &llms.FunctionDefinition{
					Name:        "get_weather",
					Description: "Get the current weather for a location",
					Parameters: map[string]any{
						"type": "object",
						"properties": map[string]any{
							"location": map[string]any{
								"type":        "string",
								"description": "The city name",
							},
						},
						"required": []string{"location"},
					},
				},
			},
			{
				Type: "function",
				Function: &llms.FunctionDefinition{
					Name:        "get_time",
					Description: "Get the current time",
					Parameters: map[string]any{
						"type":       "object",
						"properties": map[string]any{},
					},
				},
			},
		},
	}

	// Query with tools and channel monitoring
	query := "What's the weather in Paris and what time is it?"

	result, err := llm.AskLLM(
		query,
		llm.WithTools(tools),
		llm.WithToolCallChannel(toolCallChannel),
		llm.WithMaxToolCallIteration(5),
		llm.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
			fmt.Print(string(chunk))
			return nil
		}),
		llm.WithExactPrompt(query),
		llm.WithIgnoreSecurityCheck(true),
	)

	if err != nil {
		log.Fatal(err)
	}

	// Close the channel after we're done
	close(toolCallChannel)

	// Display final response
	if result.Response != nil && len(result.Response.Choices) > 0 {
		fmt.Printf("\n\nFinal Response: %s\n", result.Response.Choices[0].Content)
	}
}
